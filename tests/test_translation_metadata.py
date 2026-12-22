"""Tests for `apply_translation_metadata` and the `target_language` flow
through `epub_safe_write`.

Covers three DC/OPF fields written at output-EPUB-write time:
  * `dc:language` is replaced with the target language (single entry,
    not duplicated alongside the source language)
  * `dc:contributor` "Libyx EPUB Translator" is appended exactly once
    (no opf:role attribute — EPUB 3.3 only allows dir/id/xml:lang on
    dc:contributor), preserving any existing contributor rows
  * `<meta property="dcterms:modified">` is set by ebooklib's writer
    using the `mtime` option `epub_safe_write` passes — a correct UTC
    timestamp at second precision. Verified via round-trip read-back
    of an EPUB written by `epub_safe_write`.

The bug this guards against: pre-fix output EPUBs inherited
`<dc:language>en</dc:language>` from the source even after translation
to Swedish. Readers applied wrong-language hyphenation, screen readers
picked the wrong voice, and epubcheck flagged inconsistency.
"""

from __future__ import annotations

import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from app.epub_backend import Book, read_book, new_book, new_document, new_ncx, new_nav, TocLink, documents
import pytest


from app.epub import (
    _DC_NS,
    _OPF_NS,
    _OPF_ROLE_ATTR,
    _TRANSLATOR_NAME,
    _TRANSLATOR_ROLE,
    apply_translation_metadata,
    epub_safe_write,
)


# ── Fixture ────────────────────────────────────────────────────────────────


def _make_minimal_book(*, language: str = "en") -> Book:
    """Minimal valid EpubBook used as a clean slate for each test.

    Mirrors the fixture pattern in `test_epub_safe_write.py` /
    `test_auto_normalize_pipeline.py`: one chapter, one TOC link, an
    NCX + nav for write_epub. The default `language="en"` simulates the
    typical post-`read_epub` state where the source language is still
    in the metadata dict.
    """
    book = new_book()
    book.set_identifier("test-id")
    book.set_title("Test Book")
    book.set_language(language)

    item = new_document(
        uid="ch1", file_name="ch1.xhtml", title="Chapter 1", lang=language,
    )
    item.set_content(b"<html><body><p>Hello</p></body></html>")
    book.add_item(item)
    book.spine = [item]
    book.toc = [TocLink("ch1.xhtml", "Chapter 1", uid="ch1-link")]
    book.add_item(new_ncx())
    book.add_item(new_nav())
    return book


def _languages(book: Book) -> list[str]:
    return [v for (v, _others) in book.metadata.get(_DC_NS, {}).get("language", [])]


def _contributors(book: Book) -> list[tuple[str, dict]]:
    return [
        (v, dict(others or {}))
        for (v, others) in book.metadata.get(_DC_NS, {}).get("contributor", [])
    ]


def _modified_metas(book: Book) -> list[tuple[str, dict]]:
    """Return only the `dcterms:modified` entries in book.metadata[OPF][None]."""
    rows = book.metadata.get(_OPF_NS, {}).get(None, []) or []
    return [
        (v, dict(others or {}))
        for (v, others) in rows
        if (others or {}).get("property") == "dcterms:modified"
    ]


# ── 1. dc:language is replaced (not appended) ──────────────────────────────


def test_language_is_replaced_not_appended() -> None:
    """`set_language("en")` in the source put a single language row in
    metadata. After applying with target="sv", there must be exactly one
    language row, equal to "sv".

    A naive implementation that calls `book.set_language(target_language)`
    would append, leaving both "en" and "sv" — readers would then guess
    which to honor (often the first), defeating the fix.
    """
    book = _make_minimal_book(language="en")
    assert _languages(book) == ["en"], "fixture sanity"

    apply_translation_metadata(book, "sv")

    assert _languages(book) == ["sv"], (
        f"expected single 'sv' language row, got {_languages(book)!r}"
    )
    # The convenience attribute should track too — other ebooklib helpers
    # read `book.language` directly.
    assert book.language == "sv"


# ── 2. dc:contributor is appended once ──────────────────────────────────────


def test_translator_contributor_added_once() -> None:
    """The translator row must have value 'Libyx EPUB Translator' and no
    opf:role attribute (EPUB 3.3 rejects opf:role on dc:contributor).
    The idempotency check in apply_translation_metadata matches on value
    alone.
    """
    book = _make_minimal_book()
    apply_translation_metadata(book, "sv")

    contribs = _contributors(book)
    matching = [
        (v, o) for (v, o) in contribs
        if v == _TRANSLATOR_NAME
    ]
    assert len(matching) == 1, (
        f"expected exactly one Libyx translator row; got {contribs!r}"
    )
    assert matching[0][1] == {}, (
        f"expected no attributes on Libyx contributor; got {matching[0][1]!r}"
    )


# ── 3. dcterms:modified appears in output EPUB at ISO 8601 UTC ─────────────


def test_dcterms_modified_round_trip_iso_utc(tmp_path: Path) -> None:
    """Format must be `YYYY-MM-DDTHH:MM:SSZ` — no microseconds, no offset.
    EPUB 3 spec requires second precision and trailing 'Z' for UTC.

    Verified via round-trip read of a written EPUB: ebooklib's writer
    emits this row from the `mtime` option `epub_safe_write` passes,
    not from `book.metadata` (the writer ignores any dict-side
    dcterms:modified entry — see `apply_translation_metadata` docstring).
    """
    book = _make_minimal_book()
    out = tmp_path / "ts.epub"
    epub_safe_write(book, out, target_language="sv")

    re_read = read_book(out, ignore_ncx=True)
    metas = _modified_metas(re_read)
    assert len(metas) == 1, (
        f"expected one dcterms:modified row in output, got {metas!r}"
    )

    timestamp, _others = metas[0]
    assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", timestamp), (
        f"timestamp does not match EPUB 3 spec format: {timestamp!r}"
    )
    # Must parse as UTC and be close to now — guards against the
    # naive-localtime-mislabeled-as-UTC bug if `mtime` ever stops being
    # passed.
    parsed = datetime.strptime(timestamp, "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc
    )
    delta = abs((parsed - datetime.now(timezone.utc)).total_seconds())
    assert delta < 120, (
        f"timestamp {timestamp!r} drifted >120s from current UTC — "
        "likely written as naive local time"
    )


# ── 4. Idempotency ─────────────────────────────────────────────────────────


def test_helper_is_idempotent() -> None:
    """Two consecutive calls must produce the same shape: one Libyx
    contributor, one language row. A bug here surfaces as the ebook
    accumulating duplicate metadata across resumed writes (jobs.py
    finalize-then-normalize calls write twice on the same in-memory
    book object during the post-normalize colophon refresh).

    `dcterms:modified` is not asserted at the dict level here; ebooklib's
    writer emits exactly one such row from its `mtime` option regardless
    of dict state. See `test_dcterms_modified_round_trip_iso_utc` for
    the round-trip assertion.
    """
    book = _make_minimal_book()
    apply_translation_metadata(book, "sv")
    apply_translation_metadata(book, "sv")

    assert _languages(book) == ["sv"]

    epyx_rows = [
        (v, o) for (v, o) in _contributors(book)
        if v == _TRANSLATOR_NAME
    ]
    assert len(epyx_rows) == 1, (
        f"second call duplicated translator contributor: {epyx_rows!r}"
    )


# ── 5. Existing creator + foreign contributor are preserved ────────────────


def test_existing_creator_and_contributor_preserved() -> None:
    """Books may ship with their own creator (author) and a different
    contributor (e.g. a previous human translator on a multilingual
    work). The Libyx row must be added without disturbing either of
    those. The pre-existing contributor uses Clark notation for opf:role
    to mirror what ebooklib's reader produces from real-world EPUBs
    (observed in an Epyx work dir, job fde9d65e2706:
    `dc:contributor opf:role="bkp"` parses to `others=
    {'{http://www.idpf.org/2007/opf}role': 'bkp'}`).
    """
    book = _make_minimal_book()
    book.add_metadata("DC", "creator", "Original Author")
    book.add_metadata(
        "DC", "contributor", "Original Translator",
        {_OPF_ROLE_ATTR: "trl"},
    )

    apply_translation_metadata(book, "sv")

    creators = book.metadata.get(_DC_NS, {}).get("creator", [])
    creator_values = [v for (v, _o) in creators]
    assert "Original Author" in creator_values, (
        f"original creator was dropped; got {creators!r}"
    )

    contribs = _contributors(book)
    contrib_values = [v for (v, _o) in contribs]
    assert "Original Translator" in contrib_values, (
        f"existing contributor was dropped; got {contribs!r}"
    )
    assert _TRANSLATOR_NAME in contrib_values, (
        f"Libyx contributor row missing; got {contribs!r}"
    )


# ── 6. End-to-end via epub_safe_write — read-back assertion ────────────────


def test_epub_safe_write_writes_metadata_visible_in_round_trip(
    tmp_path: Path,
) -> None:
    """epub_safe_write(book, path, target_language=...) must produce an
    EPUB whose OPF, when read back via ebooklib, exposes the new
    metadata. This is the contract the production write sites depend
    on; without round-trip verification, a regression in ebooklib's
    write_epub or our metadata-dict shape would slip through.
    """
    book = _make_minimal_book(language="en")
    out = tmp_path / "translated.epub"

    epub_safe_write(book, out, target_language="sv")

    re_read = read_book(out, ignore_ncx=True)
    assert _languages(re_read) == ["sv"], (
        f"language did not round-trip; got {_languages(re_read)!r}"
    )

    contribs = _contributors(re_read)
    epyx_matches = [
        (v, o) for (v, o) in contribs
        if v == _TRANSLATOR_NAME
    ]
    assert len(epyx_matches) == 1, (
        f"translator contributor did not round-trip; got {contribs!r}"
    )

    metas = _modified_metas(re_read)
    assert len(metas) == 1, (
        f"dcterms:modified did not round-trip; got {metas!r}"
    )
    assert re.match(
        r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", metas[0][0]
    ), f"timestamp format mangled by round-trip: {metas[0][0]!r}"


# ── 7. Spine reading direction for RTL targets ─────────────────────────────


def test_rtl_target_sets_spine_direction() -> None:
    """An RTL target sets `book.direction='rtl'`, which ebooklib serialises as
    the spine's `page-progression-direction` (EPUB 3.3 §5.7.1) — the book-level
    counterpart to per-document `dir="rtl"` on <html>. Accepts both the English
    name and the BCP-47 code (both resolve through _ENGLISH_TO_BCP47)."""
    for lang in ("Arabic", "he", "Persian", "ur"):
        book = _make_minimal_book()
        apply_translation_metadata(book, lang)
        assert book.direction == "rtl", f"{lang}: expected rtl spine direction"


def test_ltr_target_leaves_direction_unset() -> None:
    """A Latin/LTR (or CJK) target must not set a reading direction."""
    for lang in ("Swedish", "sv", "German", "Japanese"):
        book = _make_minimal_book()
        apply_translation_metadata(book, lang)
        assert book.direction is None, f"{lang}: unexpected spine direction"


def test_rtl_spine_direction_round_trips(tmp_path: Path) -> None:
    """The spine page-progression-direction must survive write→read."""
    book = _make_minimal_book()
    out = tmp_path / "rtl.epub"
    epub_safe_write(book, out, target_language="Arabic")

    re_read = read_book(out, ignore_ncx=True)
    assert re_read.direction == "rtl", (
        f"spine direction did not round-trip; got {re_read.direction!r}"
    )


def test_rtl_target_sets_direction_on_every_document() -> None:
    """The per-document `dir="rtl"` rides on `item.direction`: ebooklib rebuilds
    the root <html> on write and only re-emits `dir` from that attribute, so the
    one `_apply_output_language` set on the chapter tree never shipped
    (docs/I18N_INVESTIGATION.md F3.2)."""
    book = _make_minimal_book()
    apply_translation_metadata(book, "Arabic")
    docs = list(documents(book))
    assert docs
    assert all(item.direction == "rtl" for item in docs)


def test_rtl_document_direction_reaches_the_shipped_file(tmp_path: Path) -> None:
    """What matters is the attribute on the written <html>, not the object."""
    book = _make_minimal_book()
    out = tmp_path / "rtl.epub"
    epub_safe_write(book, out, target_language="Hebrew")
    with zipfile.ZipFile(out) as zf:
        doc = zf.read([n for n in zf.namelist() if n.endswith("ch1.xhtml")][0]).decode()
    html_tag = re.search(r"<html[^>]*>", doc).group(0)
    assert 'dir="rtl"' in html_tag, html_tag
    assert 'lang="he"' in html_tag, html_tag


def test_vertical_cjk_source_keeps_its_page_progression() -> None:
    """`rtl` page progression also means vertical CJK columns, and that source
    CSS is restored verbatim on write — clearing the spine would leave the
    columns paging the wrong way. Measured on two real books (a Traditional
    Chinese and a Japanese novel, both `writing-mode: vertical-rl` with
    `page-progression-direction="rtl"`). Only vertical-capable targets inherit
    it, and `dir` on the documents follows the SCRIPT, not the spine."""
    for lang in ("Japanese", "Mandarin (Traditional)", "Mandarin (Simplified)"):
        book = _make_minimal_book(language="ja")
        book.set_direction("rtl")
        apply_translation_metadata(book, lang)
        assert book.direction == "rtl", f"{lang}: vertical progression was dropped"
        assert all(item.direction is None
                   for item in documents(book)), lang

    # A vertical source that was NOT vertical keeps its nothing.
    book = _make_minimal_book(language="ja")
    apply_translation_metadata(book, "Japanese")
    assert book.direction is None


def test_ltr_target_clears_direction_inherited_from_an_rtl_source() -> None:
    """ebooklib reads the SOURCE spine's page-progression-direction into
    `book.direction` on open; a Swedish translation of an Arabic book shipped
    with an RTL spine (F3.3). The translation's direction is never inherited."""
    book = _make_minimal_book(language="ar")
    book.set_direction("rtl")
    for item in documents(book):
        item.direction = "rtl"
    apply_translation_metadata(book, "Swedish")
    assert book.direction is None
    assert all(item.direction is None
               for item in documents(book))


def test_epub_safe_write_without_target_language_skips_translation_metadata(
    tmp_path: Path,
) -> None:
    """Backwards-compatible default: callers that don't pass
    target_language must NOT get a translator contributor row added,
    and the existing `<dc:language>` must be preserved. This protects
    `test_epub_safe_write.py` and any future intermediate-state dump
    that shouldn't claim to be a translation.

    `<meta property="dcterms:modified">` is *not* asserted absent here:
    ebooklib's writer always emits one such row regardless of input,
    using the `mtime` option `epub_safe_write` always passes. That
    behaviour predates this fix.
    """
    book = _make_minimal_book(language="en")
    out = tmp_path / "untouched.epub"

    epub_safe_write(book, out)  # no target_language

    re_read = read_book(out, ignore_ncx=True)
    assert _languages(re_read) == ["en"], (
        f"language was changed without target_language; got {_languages(re_read)!r}"
    )
    contribs = _contributors(re_read)
    assert not any(v == _TRANSLATOR_NAME for (v, _o) in contribs), (
        f"translator contributor was added without target_language; got {contribs!r}"
    )
