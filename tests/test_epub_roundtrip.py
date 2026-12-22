"""Round-trip validation for epub_safe_write output.

Output EPUBs were previously validated only via lxml.etree.fromstring on
individual chapters. Spec-level errors spanning the whole package
(broken manifest references, duplicate item IDs after colophon injection,
spine/manifest divergence, safe_id collisions overwriting chapters) could
slip past the entire suite and only surface when a reader displayed the
result.

These tests build a mini EPUB in-memory, write via epub_safe_write, read
back with ebooklib, and assert structural integrity. No epubcheck dependency
— library-only checks runnable in CI without external binaries.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
from app.epub_backend import Book, read_book, new_book, new_document, new_resource, new_ncx, new_nav, TocHeading, TocLeaf, stylesheets, images

from app.epub import (
    _DC_NS,
    _OPF_NS,
    _OPF_ROLE_ATTR,
    _TRANSLATOR_NAME,
    _TRANSLATOR_ROLE,
    epub_safe_write,
)

# Minimal 1×1 white PNG (67 bytes, hardcoded to avoid Pillow dependency)
_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff"
    b"?\x00\x05\xfe\x02\xfe\xdc\xccY\xe7\x00\x00\x00\x00IEND\xaeB`\x82"
)

_CSS_BYTES = b"body { font-family: serif; font-size: 1em; }"

_CH1_CONTENT = b"<html><body><p>Chapter one content.</p></body></html>"
_CH2_CONTENT = b"<html><body><p>Chapter two content.</p></body></html>"
_CH3_CONTENT = b"<html><body><p>Chapter three content.</p></body></html>"


# ── Builder ────────────────────────────────────────────────────────────────


def _build_mini_epub(*, language: str = "en") -> Book:
    """Build a small but structurally complete EpubBook for round-trip tests.

    Three chapters (IDs mix simple, dot-separated, and underscore),
    one CSS stylesheet, one image, nested TOC, spine in order.
    """
    book = new_book()
    book.set_identifier("roundtrip-test-id")
    book.set_title("Test Book")
    book.set_language(language)
    book.add_metadata("DC", "creator", "Test Author")

    # CSS
    css = new_resource(
        uid="style",
        file_name="style/main.css",
        media_type="text/css",
        content=_CSS_BYTES,
    )
    book.add_item(css)

    # Image
    img = new_resource(
        uid="cover-img",
        file_name="images/cover.png",
        media_type="image/png",
        content=_PNG_1X1,
    )
    book.add_item(img)

    # Chapters — IDs include punctuation variants (chapter.2 vs chapter_2)
    ch1 = new_document(
        uid="chapter1", file_name="chapter1.xhtml", title="Chapter One", lang=language
    )
    ch1.set_content(_CH1_CONTENT)
    book.add_item(ch1)

    ch2 = new_document(
        uid="chapter.2", file_name="chapter2.xhtml", title="Chapter Two", lang=language
    )
    ch2.set_content(_CH2_CONTENT)
    book.add_item(ch2)

    ch3 = new_document(
        uid="ch_3", file_name="chapter3.xhtml", title="Chapter Three", lang=language
    )
    ch3.set_content(_CH3_CONTENT)
    book.add_item(ch3)

    book.spine = [ch1, ch2, ch3]

    # Nested TOC: [leaf, heading over two leaves]
    book.toc = [
        TocLeaf("chapter1.xhtml", "Chapter One", uid="l1"),
        TocHeading("Part I", children=[
            TocLeaf("chapter2.xhtml", "Chapter Two", uid="l2"),
            TocLeaf("chapter3.xhtml", "Chapter Three", uid="l3"),
        ]),
    ]
    book.add_item(new_ncx())
    book.add_item(new_nav())
    return book


# ── Helpers ────────────────────────────────────────────────────────────────


def _write_and_read(book: Book, tmp_path: Path, **kwargs) -> Book:
    out = tmp_path / "out.epub"
    epub_safe_write(book, out, **kwargs)
    return read_book(out, ignore_ncx=True)


def _languages(book: Book) -> list[str]:
    return [v for (v, _) in book.metadata.get(_DC_NS, {}).get("language", [])]


def _contributors(book: Book) -> list[tuple[str, dict]]:
    return [
        (v, dict(others or {}))
        for (v, others) in book.metadata.get(_DC_NS, {}).get("contributor", [])
    ]


def _modified_metas(book: Book) -> list[tuple[str, dict]]:
    rows = book.metadata.get(_OPF_NS, {}).get(None, []) or []
    return [
        (v, dict(others or {}))
        for (v, others) in rows
        if (others or {}).get("property") == "dcterms:modified"
    ]


# ── Test 1: round-trip read succeeds ──────────────────────────────────────


def test_roundtrip_read_succeeds(tmp_path: Path) -> None:
    """Writing and reading back must not raise any exception.

    The most basic structural check: the EPUB zip is not corrupted and
    ebooklib's OPF parser succeeds. Catches truncated writes, encoding
    errors, and malformed OPF that only surface on read."""
    book = _build_mini_epub()
    rt = _write_and_read(book, tmp_path, target_language="sv")
    assert rt is not None


# ── Test 2: manifest/spine consistency ────────────────────────────────────


def test_manifest_spine_consistency(tmp_path: Path) -> None:
    """Every item referenced in the spine must exist in the manifest.

    Broken manifest references are invisible to lxml chapter-parsing but
    cause readers to skip or crash on the missing chapter."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")

    manifest_ids = {item.get_id() for item in rt.get_items()}
    spine_ids = {item_id for (item_id, _linear) in rt.spine}

    orphaned = spine_ids - manifest_ids
    assert not orphaned, (
        f"Spine references item IDs not in manifest: {orphaned}"
    )


# ── Test 3: item ID uniqueness ─────────────────────────────────────────────


def test_item_id_uniqueness(tmp_path: Path) -> None:
    """No two manifest items may share the same ID.

    Duplicate IDs can arise from colophon injection adding a nav item
    that collides with the existing nav, or from safe_id hash conflicts.
    Readers are free to reject EPUBs with duplicate manifest IDs."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")

    ids = [item.get_id() for item in rt.get_items()]
    assert len(ids) == len(set(ids)), (
        f"Duplicate manifest IDs found: "
        + str([x for x in ids if ids.count(x) > 1])
    )


# ── Test 4: byte identity on non-XHTML items ──────────────────────────────


def test_css_bytes_identical_after_roundtrip(tmp_path: Path) -> None:
    """CSS content must survive round-trip byte-for-byte.

    ebooklib re-serializes XHTML but passes binary items (CSS, fonts,
    images) through as-is. If this breaks, stylesheets may be corrupted."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")
    css_item = rt.get_item_with_id("style")
    assert css_item is not None, "CSS item 'style' not found after round-trip"
    assert css_item.get_content() == _CSS_BYTES, (
        f"CSS bytes changed during round-trip: got {css_item.get_content()!r}"
    )


def test_image_bytes_identical_after_roundtrip(tmp_path: Path) -> None:
    """PNG image content must survive round-trip byte-for-byte."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")
    img_item = rt.get_item_with_id("cover-img")
    assert img_item is not None, "Image item 'cover-img' not found after round-trip"
    assert img_item.get_content() == _PNG_1X1, (
        "Image bytes changed during round-trip"
    )


# ── Test 5: DC metadata preserved ─────────────────────────────────────────


def test_language_replaced_after_roundtrip(tmp_path: Path) -> None:
    """The dc:language in the output EPUB must be the target language,
    not the source language. A single entry, not both appended."""
    rt = _write_and_read(_build_mini_epub(language="en"), tmp_path, target_language="sv")
    langs = _languages(rt)
    assert langs == ["sv"], (
        f"expected ['sv'] after round-trip with target_language='sv'; got {langs!r}"
    )


def test_translator_contributor_present_after_roundtrip(tmp_path: Path) -> None:
    """dc:contributor 'Libyx EPUB Translator' must be present in the output
    EPUB (added by apply_translation_metadata, no opf:role attribute —
    EPUB 3.3 only allows dir/id/xml:lang on dc:contributor)."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")
    contribs = _contributors(rt)
    epyx_rows = [
        (v, o) for (v, o) in contribs
        if v == _TRANSLATOR_NAME
    ]
    assert len(epyx_rows) == 1, (
        f"expected exactly one Libyx translator contributor; got {contribs!r}"
    )


def test_original_creator_preserved_after_roundtrip(tmp_path: Path) -> None:
    """Original dc:creator must survive the write — apply_translation_metadata
    must not drop author metadata."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")
    creators = [v for (v, _) in rt.metadata.get(_DC_NS, {}).get("creator", [])]
    assert "Test Author" in creators, (
        f"original creator was dropped; got {creators!r}"
    )


def test_dcterms_modified_iso_utc_after_roundtrip(tmp_path: Path) -> None:
    """dcterms:modified must be a valid EPUB 3 UTC timestamp (YYYY-MM-DDTHH:MM:SSZ)
    and within 120 seconds of the current UTC time."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")
    metas = _modified_metas(rt)
    assert len(metas) == 1, f"expected one dcterms:modified; got {metas!r}"
    ts = metas[0][0]
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", ts), (
        f"timestamp does not match EPUB 3 format: {ts!r}"
    )
    parsed = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    delta = abs((parsed - datetime.now(timezone.utc)).total_seconds())
    assert delta < 120, f"timestamp drifted {delta:.0f}s from current UTC"


# ── Test 6: safe_id collision protection ──────────────────────────────────


def test_collision_ids_survive_with_distinct_content(tmp_path: Path) -> None:
    """Two manifest items whose IDs differ only in punctuation
    ('chapter.1' vs 'chapter_1') must both survive round-trip with their
    original content intact — not overwritten by each other.

    This is the structural round-trip assertion complementing the
    test_safe_id.py unit test for safe_id(). At the EPUB level, different
    file_names guarantee they live in separate zip entries and don't collide
    during epub_safe_write."""
    book = new_book()
    book.set_identifier("collision-test")
    book.set_title("Collision Test")
    book.set_language("en")

    dot_content = b"<html><body><p>Chapter dot one.</p></body></html>"
    under_content = b"<html><body><p>Chapter underscore one.</p></body></html>"

    ch_dot = new_document(
        uid="chapter.1", file_name="chapter-dot.xhtml",
        title="Chapter Dot", lang="en",
    )
    ch_dot.set_content(dot_content)
    book.add_item(ch_dot)

    ch_under = new_document(
        uid="chapter_1", file_name="chapter-under.xhtml",
        title="Chapter Under", lang="en",
    )
    ch_under.set_content(under_content)
    book.add_item(ch_under)

    book.spine = [ch_dot, ch_under]
    book.toc = [
        TocLeaf("chapter-dot.xhtml", "Dot", uid="l1"),
        TocLeaf("chapter-under.xhtml", "Under", uid="l2"),
    ]
    book.add_item(new_ncx())
    book.add_item(new_nav())

    rt = _write_and_read(book, tmp_path, target_language="sv")

    dot_rt = rt.get_item_with_id("chapter.1")
    under_rt = rt.get_item_with_id("chapter_1")

    assert dot_rt is not None, "chapter.1 missing after round-trip"
    assert under_rt is not None, "chapter_1 missing after round-trip"

    # Content must remain distinct — not overwritten by the other
    assert dot_rt.get_content() != under_rt.get_content(), (
        "Both items have identical content — round-trip collision suspected"
    )
    assert b"dot one" in dot_rt.get_content(), (
        f"chapter.1 content corrupted: {dot_rt.get_content()!r}"
    )
    assert b"underscore one" in under_rt.get_content(), (
        f"chapter_1 content corrupted: {under_rt.get_content()!r}"
    )


# ── Test 7: idempotent double-write ───────────────────────────────────────


def test_double_write_structure_identical(tmp_path: Path) -> None:
    """Writing the round-tripped book a second time must produce the same
    structure as the first write. Colophon injection must not duplicate
    items on the second pass."""
    book = _build_mini_epub()

    out1 = tmp_path / "out1.epub"
    out2 = tmp_path / "out2.epub"

    epub_safe_write(book, out1, target_language="sv")
    rt1 = read_book(out1, ignore_ncx=True)

    # Write again from the round-tripped book
    epub_safe_write(rt1, out2, target_language="sv")
    rt2 = read_book(out2, ignore_ncx=True)

    ids1 = sorted(i.get_id() for i in rt1.get_items())
    ids2 = sorted(i.get_id() for i in rt2.get_items())
    assert ids1 == ids2, (
        f"Second write produced different item IDs.\n"
        f"  first:  {ids1}\n"
        f"  second: {ids2}"
    )

    # Language must be sv after both writes
    assert _languages(rt2) == ["sv"]

    # Translator contributor must appear exactly once after second write
    contribs2 = _contributors(rt2)
    epyx_rows = [
        (v, o) for (v, o) in contribs2
        if v == _TRANSLATOR_NAME
    ]
    assert len(epyx_rows) == 1, (
        f"Second write duplicated translator contributor: {contribs2!r}"
    )


# ── Test 8: TOC structure preserved ───────────────────────────────────────


def test_toc_structure_preserved_after_roundtrip(tmp_path: Path) -> None:
    """book.toc shape must survive write → read intact.

    The mini epub uses [leaf, heading over two leaves], two levels.
    After round-trip the structure, entry count, and hrefs must match.
    Titles are not checked — they may be translated at runtime by
    translate_book_toc before the next write."""
    rt = _write_and_read(_build_mini_epub(), tmp_path, target_language="sv")

    toc = rt.toc
    assert len(toc) == 2, f"expected 2 top-level toc entries; got {len(toc)}"

    # First entry: plain leaf to chapter1.xhtml
    first = toc[0]
    assert isinstance(first, TocLeaf), f"expected TocLeaf, got {type(first)}"
    assert "chapter1.xhtml" in first.href, (
        f"first TOC leaf href unexpected: {first.href!r}"
    )

    # Second entry: a heading over two leaves
    second = toc[1]
    assert isinstance(second, TocHeading), (
        f"expected TocHeading, got {type(second)}")
    children = second.children
    assert len(children) == 2, f"expected 2 child leaves; got {len(children)}"

    child_hrefs = [c.href for c in children]
    assert any("chapter2.xhtml" in h for h in child_hrefs), (
        f"chapter2.xhtml not found in child hrefs: {child_hrefs!r}"
    )
    assert any("chapter3.xhtml" in h for h in child_hrefs), (
        f"chapter3.xhtml not found in child hrefs: {child_hrefs!r}"
    )
