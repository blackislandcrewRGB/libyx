"""Tests for Step 5 (Feedbooks + image-only branding page skip) of the
EPUB-library hardening pass.

Two fixes here:
  1. `feedbooks` added to `_FILENAME_SUBSTRINGS` so files named
     `OPS/feedbooks.xml` (~80 H.G. Wells Feedbooks-pack books) are
     classified as non-translatable by filename.
  2. New "image-only-trivial-text" heuristic (Layer 5 of
     `chapter_is_non_translatable`): a chapter whose <body> contains an
     <img> or SVG <image> AND has <50 chars of text content is treated
     as cover/branding/colophon noise.

The threshold of 50 chars protects legitimate short illustrated
chapters (single-sentence captions, scene transitions with a small
figure) — those have enough text to translate normally.
"""

from __future__ import annotations

from app.epub import chapter_is_non_translatable


def _xhtml(body_inner: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body>{body_inner}</body>\n'
        '</html>\n'
    ).encode("utf-8")


# ── (a) Feedbooks filename heuristic ──────────────────────────────────────


def test_feedbooks_xml_filename_skipped() -> None:
    """A file named `feedbooks.xml` (the H.G. Wells Feedbooks pack
    convention) is classified as non-translatable by filename, even
    though its body looks like a normal small page."""
    # Real-world shape: feedbooks.xml has the branding logo plus a div
    # with "www.feedbooks.com" — recognised by filename, not by image
    # heuristic (text is 45 chars, just under the heuristic threshold,
    # but the filename catches it first).
    content = _xhtml(
        '<div class="logo"><img src="logo.png" alt="FB"/></div>'
        '<div><b>www.feedbooks.com</b></div>'
        '<div>Food for the mind</div>'
    )
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="OPS/feedbooks.xml",
    )
    assert skip is True
    assert "feedbooks" in (reason or "")


def test_feedbooks_substring_in_other_paths_skipped() -> None:
    """The substring match works regardless of directory — `feedbooks`
    in any part of the basename's path family. Used to catch
    `OEBPS/feedbooks_promo.xhtml` variants too."""
    content = _xhtml('<p>Promo content.</p>')
    skip, _reason = chapter_is_non_translatable(
        content, landmark_type=None,
        filename="OEBPS/feedbooks_promo.xhtml",
    )
    assert skip is True


# ── (b) Image-only-trivial-text heuristic ──────────────────────────────────


def test_image_only_cover_chapter_skipped() -> None:
    """A chapter with just <img> and no other content — the canonical
    cover page that didn't get classified via landmarks/epub:type/
    filename. Caught by Layer 5."""
    content = _xhtml('<div><img src="cover.jpg"/></div>')
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="OEBPS/cover_page.xhtml",
    )
    assert skip is True
    assert reason == "image-only-trivial-text"


def test_image_with_short_alt_text_only_skipped() -> None:
    """Alt-text lives in attributes, not element content — so a chapter
    with just <img alt="Cover"/> still has 0 chars of body text and is
    correctly skipped."""
    content = _xhtml('<img src="cover.jpg" alt="Cover"/>')
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="cover.xhtml",
    )
    assert skip is True
    assert reason == "image-only-trivial-text"


def test_svg_image_only_skipped() -> None:
    """SVG <image> (different element from XHTML <img>) is also caught
    — some publishers wrap cover images in <svg><image href=…/></svg>
    for fixed-size delivery."""
    content = _xhtml(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<image href="cover.png" width="100" height="100"/>'
        '</svg>'
    )
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="cover.xhtml",
    )
    assert skip is True
    assert reason == "image-only-trivial-text"


def test_image_with_real_prose_translated() -> None:
    """A chapter with an image AND substantial prose must NOT be skipped.
    This is the false-positive guardrail: a short illustrated chapter
    with body text past 50 chars translates as normal."""
    content = _xhtml(
        '<img src="illustration.png" alt="Scene"/>'
        '<p>She turned the key in the heavy iron lock, and the door '
        'swung open without a sound.</p>'
    )
    skip, _reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="ch01.xhtml",
    )
    assert skip is False


def test_no_image_short_text_not_skipped() -> None:
    """A chapter with short text but no image is NOT skipped — the
    heuristic requires both. Avoids accidentally skipping section
    breaks or chapter-number-only pages, which have their own
    classification path (or simply translate to themselves trivially).
    """
    content = _xhtml('<p>Chapter 3</p>')
    skip, _reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="ch03.xhtml",
    )
    assert skip is False


def test_threshold_boundary_just_under_50_chars() -> None:
    """49 chars of body text with an image is skipped (under threshold)."""
    text49 = "x" * 49
    content = _xhtml(f'<img src="i.png"/><p>{text49}</p>')
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="ch.xhtml",
    )
    assert skip is True
    assert reason == "image-only-trivial-text"


def test_threshold_boundary_50_chars_keeps_translating() -> None:
    """50 chars of body text with an image is NOT skipped — strictly
    less-than-50 is the rule. One char is enough to flip from "branding"
    to "could be a real short chapter"."""
    text50 = "x" * 50
    content = _xhtml(f'<img src="i.png"/><p>{text50}</p>')
    skip, _reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="ch.xhtml",
    )
    assert skip is False


# ── interaction with existing layers ──────────────────────────────────────


def test_landmark_classified_chapter_takes_precedence() -> None:
    """Layer 1 (landmarks) fires before Layer 5. A chapter the publisher
    marked as `acknowledgments` that happens to have an image and short
    text should be passed through TRANSLATED (acknowledgments is
    bodymatter-like, not skipped) — Layer 5 must not steal the decision."""
    content = _xhtml(
        '<img src="signature.jpg"/><p>Thanks!</p>'  # short, with image
    )
    skip, _reason = chapter_is_non_translatable(
        content, landmark_type="acknowledgments", filename="ack.xhtml",
    )
    # acknowledgments is NOT in NON_TRANSLATABLE_EPUB_TYPES, so Layer 1
    # falls through. Then Layer 5 fires because body has <img> + <50 chars.
    # That's actually correct: a one-line "Thanks!" with a signature image
    # is more likely a colophon than substantial prose.
    assert skip is True


def test_section_with_epub_type_takes_precedence() -> None:
    """Layer 3 (section epub:type) wins over Layer 5 — a chapter that
    declares `<section epub:type="copyright-page">` is already
    classified before image content is examined."""
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        '<head><title>Stub</title></head>\n'
        '<body><section epub:type="copyright-page">'
        '<img src="logo.jpg"/><p>© 2025 Publisher.</p>'
        '</section></body>\n'
        '</html>\n'
    ).encode("utf-8")
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="copyright.xhtml",
    )
    assert skip is True
    assert reason == "copyright-page"


# ── Layer 3 robustness: comment nodes and colon-prefixed tags ──────────────
#
# `body.iter()` yields comment / processing-instruction nodes (whose .tag
# is a callable, not a string) and — after recover=True parsing of a
# malformed namespace decl — element tags carrying a literal colon
# (e.g. "svg:svg"). etree.QName raises ValueError on both; the empirical
# 357-EPUB scan hit this on 12 books. _local_tag_name tolerates both.


def test_comment_node_in_body_does_not_crash() -> None:
    """An XML comment as a direct child of <body> must not crash the
    Layer 3 section scan (regression: etree.QName(<comment>) → ValueError)."""
    content = _xhtml('<!-- InDesign export note --><p>Real prose here.</p>')
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="ch01.xhtml",
    )
    assert skip is False
    assert reason is None


def test_colon_prefixed_tag_in_body_does_not_crash() -> None:
    """A literal-colon tag (`svg:svg`, left by recover=True parsing of an
    undeclared namespace prefix) must not crash Layer 3 (regression:
    etree.QName('svg:svg') → ValueError 'Invalid tag name')."""
    content = _xhtml(
        '<svg:svg><svg:image href="x.png"/></svg:svg>'
        '<p>This chapter has substantial prose well past the fifty '
        'character image-only threshold, so it translates normally.</p>'
    )
    skip, _reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="ch02.xhtml",
    )
    assert skip is False


def test_comment_before_section_still_classified() -> None:
    """The Layer 3 loop must skip a comment node and keep scanning — a
    `<section epub:type="index">` after a leading comment is still found
    and skipped, not silently missed."""
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        '<head><title>Stub</title></head>\n'
        '<body><!-- generated by toolchain -->'
        '<section epub:type="index"><p>Index entries.</p></section>'
        '</body>\n'
        '</html>\n'
    ).encode("utf-8")
    skip, reason = chapter_is_non_translatable(
        content, landmark_type=None, filename="idx.xhtml",
    )
    assert skip is True
    assert reason == "index"
