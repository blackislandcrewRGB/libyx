"""Structure-fidelity receipt — the primitives, the book comparison, and the
finalize-time writer.

The primitives here produced the library-wide numbers in
`docs/STRUCTURE_FIDELITY_INVESTIGATION.md`, and `scripts/measure_structure_fidelity.py`
now imports them from `app/fidelity.py` rather than holding its own copy — so a
change that shifts what counts as a loss shifts the harness and the user-facing
receipt together, which is the point. These tests pin the distinctions that
measurement was built on, and the three the receipt adds on top: a receipt over
zero blocks is not a clean receipt, a bilingual build is not measurable, and a
chapter whose block count moved is not comparable.

Programmatically-built EPUBs keep the suite portable — no binary fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.epub_backend import Book, new_book, new_document, new_ncx, new_nav, TocLeaf

from app.epub import epub_safe_write
from app.fidelity import (
    CATEGORIES,
    FIDELITY_SCHEMA_VERSION,
    block_findings,
    clean,
    compare_epubs,
    inline_shape,
)
from app.jobs import _try_write_fidelity_receipt
from app.storage import BookPaths

_XHTML_NS = "http://www.w3.org/1999/xhtml"


# ── Builders ─────────────────────────────────────────────────────────────────


#: How many blocks a compared chapter's `<head>` contributes, which is a
#: property of the BACKEND and not of this fixture.
#:
#: `_chapter` gives every page a `<title>`, and a `<title>` is a translatable
#: block — it is in the same selector as `<p>` and `<h1>`. ebooklib drops every
#: `<head>` child on read (compensation W-10 in the backend contract), so the
#: title never reaches `compare_epubs` and contributes nothing; the replacement
#: preserves the head, so it contributes one block per compared chapter. Each
#: of the four counts below is "the paragraphs, plus this".
#:
#: The replacement's answer is the more correct of the two — a translated book
#: whose page titles were left in the source language is exactly the kind of
#: loss this receipt exists to catch — so the constant records a real gain
#: rather than papering over a regression.
_HEAD_BLOCKS = 1


def _chapter(paragraphs: list[str]) -> bytes:
    body = "\n".join(f"<p>{p}</p>" for p in paragraphs)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<html xmlns="{_XHTML_NS}"><head><title>C</title></head>'
        f"<body>{body}</body></html>"
    ).encode("utf-8")


def _build_epub(path: Path, chapters: dict[str, list[str]]) -> Path:
    book = new_book()
    book.set_identifier(f"id-{path.stem}")
    book.set_title(path.stem)
    book.set_language("en")
    items = []
    for uid, paras in chapters.items():
        item = new_document(uid=uid, file_name=f"{uid}.xhtml", title=uid, lang="en")
        item.set_content(_chapter(paras))
        book.add_item(item)
        items.append(item)
    book.spine = items
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.toc = [TocLeaf(i.file_name, i.title, f"{i.get_id()}-l") for i in items]
    epub_safe_write(book, path)
    return path


# ── The primitives ───────────────────────────────────────────────────────────


def test_emphasis_that_vanished_is_a_finding():
    out = block_findings("<p>a <em>b</em> c</p>", "<p>a b c</p>")
    assert out["lost_inline_markup"] == {"italic": 1}


def test_emphasis_respelled_is_not_a_finding():
    """`<i>`, `<em>` and `<span class="italic">` mean one thing to a reader, and
    `normalize_epub` rewrites between them on purpose. Keying on the literal tag
    would report every one of those rewrites as a loss — which is what makes
    this equivalence the single most load-bearing line in the module."""
    for after in ('<p>a <i>b</i> c</p>', '<p>a <span class="italic">b</span> c</p>'):
        assert block_findings("<p>a <em>b</em> c</p>", after) == {}, after
    assert block_findings("<p>a <strong>b</strong> c</p>", "<p>a <b>b</b> c</p>") == {}


def test_a_dropped_link_loses_both_its_text_and_its_destination():
    out = block_findings('<p>see <a href="n.xhtml#f1">1</a></p>', "<p>see</p>")
    assert out["lost_link_text"] == ["n.xhtml#f1"]
    assert out["lost_link_target"] == ["n.xhtml#f1"]


def test_an_emptied_link_loses_its_text_but_keeps_its_destination():
    """The footnote-marker failure: the link survives, the digit you tap does
    not. Reporting it as a lost destination would send the reader looking for a
    link that is still there."""
    out = block_findings('<p>see <a href="n.xhtml#f1">1</a></p>',
                         '<p>see <a href="n.xhtml#f1"></a></p>')
    assert out["lost_link_text"] == ["n.xhtml#f1"]
    assert "lost_link_target" not in out


def test_navigation_anchors_are_their_own_category_not_inline_markup():
    """An empty `<span id="page4"/>` is a page marker, and `lost_anchor` owns
    it. Counting it in the inline multiset too would report one dropped marker
    as two separate findings."""
    before, after = '<p><span id="page4"></span>text</p>', "<p>text</p>"
    assert inline_shape(before) == inline_shape(after)
    out = block_findings(before, after)
    assert out["lost_anchor"] == ["page4"]
    assert "lost_inline_markup" not in out


def test_a_dropped_break_is_split_by_whether_a_newline_replaced_it():
    """A heading re-typeset over fewer lines loses a `<br/>` and loses nothing.
    A block that came back with literal newlines instead collapses a poem into
    prose, because XHTML renders a newline as a space. Only the second is a
    defect, and only the second is in CATEGORIES."""
    retypeset = block_findings("<p>one<br/>two</p>", "<p>one two</p>")
    assert retypeset == {"lost_br": 1}

    collapsed = block_findings("<p>one<br/>two</p>", "<p>one\ntwo</p>")
    assert collapsed == {"lost_br_newline": 1}

    assert "lost_br" not in CATEGORIES
    assert "lost_br_newline" in CATEGORIES


def test_a_dropped_inline_image_is_its_own_category():
    out = block_findings('<p>a <img src="x.png"/> b</p>', "<p>a b</p>")
    assert out["lost_img"] == 1
    assert "lost_inline_markup" not in out


def test_added_markup_is_never_a_finding():
    """The receipt answers "did anything survive the trip", not "is the output
    identical". A translation that adds emphasis is not a fidelity fault."""
    assert block_findings("<p>a b c</p>", "<p>a <em>b</em> c</p>") == {}


def test_span_classes_are_kept_apart():
    """A dropped `<span class="small">` must not be masked by a surviving
    `<span class="dropcaps">` — they are different things to a reader."""
    out = block_findings(
        '<p><span class="small">a</span><span class="dropcaps">b</span></p>',
        '<p><span class="dropcaps">b</span></p>',
    )
    assert out["lost_inline_markup"] == {"span.small": 1}


# ── clean() — the three states ───────────────────────────────────────────────


def test_a_receipt_over_zero_blocks_is_not_clean():
    """"Everything survived" over nothing measured is the one sentence this
    feature exists to avoid, and it is exactly what a book finalized before the
    receipt existed would otherwise claim."""
    assert clean({"blocks_compared": 0, "findings": {}}) is False
    assert clean(None) is False
    assert clean({}) is False


def test_a_receipt_with_blocks_and_no_findings_is_clean():
    assert clean({"blocks_compared": 10, "findings": {}}) is True


def test_a_receipt_with_findings_is_not_clean():
    assert clean({"blocks_compared": 10, "findings": {"lost_img": {"blocks": 1}}}) is False


# ── Book-level comparison ────────────────────────────────────────────────────


def test_compare_epubs_counts_blocks_and_finds_the_loss(tmp_path):
    src = _build_epub(tmp_path / "src.epub",
                      {"ch1": ["a <em>b</em> c", "plain"]})
    out = _build_epub(tmp_path / "out.epub",
                      {"ch1": ["a b c", "plain"]})
    rec = compare_epubs(src, out)
    assert rec["schema_version"] == FIDELITY_SCHEMA_VERSION
    assert rec["chapters_compared"] == 1
    assert rec["blocks_compared"] == 2 + _HEAD_BLOCKS
    assert rec["findings"]["lost_inline_markup"] == {"blocks": 1, "chapters": 1}
    assert clean(rec) is False


def test_a_clean_book_reports_blocks_and_no_findings(tmp_path):
    src = _build_epub(tmp_path / "src.epub", {"ch1": ["a <em>b</em> c"]})
    out = _build_epub(tmp_path / "out.epub", {"ch1": ["x <i>y</i> z"]})
    rec = compare_epubs(src, out)
    assert rec["blocks_compared"] == 1 + _HEAD_BLOCKS
    assert rec["findings"] == {}
    assert clean(rec) is True


def test_a_chapter_whose_block_count_moved_is_skipped_not_compared(tmp_path):
    """Two blocks merged into one is drift, and D-364's detector owns it.
    Pairing by index through a mismatch would report every block after the seam
    as broken, which is how a receipt turns one real defect into forty."""
    src = _build_epub(tmp_path / "src.epub",
                      {"ch1": ["a <em>b</em>", "c <em>d</em>"]})
    out = _build_epub(tmp_path / "out.epub", {"ch1": ["a b c d"]})
    rec = compare_epubs(src, out)
    assert rec["chapters_compared"] == 0
    assert rec["chapters_skipped"] == 1
    assert rec["blocks_compared"] == 0
    assert rec["findings"] == {}
    assert clean(rec) is False  # skipped is not clean


def test_the_navigation_document_is_not_compared_like_prose(tmp_path):
    """`compare_epubs` measures the set the pipeline itself translates, using
    the pipeline's own rule. Without that, nav.xhtml is compared like a
    chapter — and its links legitimately differ between source and delivered
    (translated titles, a new colophon entry), so it contributes either a
    block-count mismatch or findings about a file no model ever saw."""
    src = _build_epub(tmp_path / "src.epub", {"ch1": ["a <em>b</em> c"]})
    out = _build_epub(tmp_path / "out.epub", {"ch1": ["a b c"]})
    rec = compare_epubs(src, out)
    assert rec["chapters_compared"] == 1, "the nav document was counted as a chapter"
    assert rec["blocks_compared"] == 1 + _HEAD_BLOCKS, (
        "the nav document's links were counted as blocks")


def test_untranslated_stamped_blocks_are_excluded(tmp_path):
    """An EPYX-UNTRANSLATED block kept its source content by design. Counting
    its markup as surviving, or its absence as lost, would both be wrong — it is
    simply not part of this measurement. The stamp sits on the block element, so
    build the delivered chapter with it rather than through the paragraph
    builder."""
    src = _build_epub(tmp_path / "src.epub", {"ch1": ["a <em>b</em> c"]})

    book = new_book()
    book.set_identifier("id-out")
    book.set_title("out")
    book.set_language("en")
    item = new_document(uid="ch1", file_name="ch1.xhtml", title="ch1", lang="en")
    item.set_content(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<html xmlns="{_XHTML_NS}"><head><title>C</title></head>'
        '<body><p data-epyx-untranslated="true">a b c</p></body></html>'
        .encode("utf-8")
    )
    book.add_item(item)
    book.spine = [item]
    book.add_item(new_ncx())
    book.add_item(new_nav())
    out = tmp_path / "out.epub"
    epub_safe_write(book, out)

    rec = compare_epubs(src, out)
    assert rec["blocks_compared"] == 0 + _HEAD_BLOCKS
    assert rec["findings"] == {}
    # `clean` is "blocks were compared and none of them was broken", so on the
    # backend that drops the head there is nothing to be clean ABOUT and the
    # receipt is not clean; on the one that keeps it, the title is a real
    # comparison that really did pass. Same rule, two inputs.
    assert clean(rec) is (_HEAD_BLOCKS > 0)


def test_samples_carry_an_excerpt_and_never_a_block_index(tmp_path):
    """D-404's rule, applied a second time: a block index is not portable
    between this app's three partitions, so a receipt travels text."""
    src = _build_epub(tmp_path / "src.epub", {"ch1": ["a <em>b</em> c"]})
    out = _build_epub(tmp_path / "out.epub", {"ch1": ["a b c"]})
    rec = compare_epubs(src, out)
    assert rec["samples"], "a finding with no evidence is not a receipt"
    s = rec["samples"][0]
    assert s["category"] == "lost_inline_markup"
    assert "<em>" in s["before"]
    assert "block" not in s and "index" not in s


# ── The finalize-time writer ─────────────────────────────────────────────────


@pytest.fixture()
def book(tmp_path):
    root = tmp_path / "book"
    root.mkdir()
    return BookPaths("bookid000000", root)


def test_the_writer_keys_the_record_by_pass_and_merges(book, tmp_path):
    _build_epub(book.source, {"ch1": ["a <em>b</em> c"]})
    out = _build_epub(tmp_path / "delivered.epub", {"ch1": ["a b c"]})

    _try_write_fidelity_receipt(paths=book, output_path=out,
                                pass_kind="translate", bilingual_mode=False)
    rec = json.loads(book.fidelity.read_text("utf-8"))
    assert set(rec) == {"translate"}
    assert rec["translate"]["output"] == "delivered.epub"

    _try_write_fidelity_receipt(paths=book, output_path=out,
                                pass_kind="polish", bilingual_mode=False)
    rec = json.loads(book.fidelity.read_text("utf-8"))
    assert set(rec) == {"translate", "polish"}, "a polish receipt erased translate's"


def test_a_bilingual_build_writes_no_receipt(book, tmp_path):
    """A bilingual output carries every source block twice, so every chapter
    would be discarded as a count mismatch and the receipt would read
    "0 chapters measurable" on a perfectly healthy book."""
    _build_epub(book.source, {"ch1": ["a <em>b</em> c"]})
    out = _build_epub(tmp_path / "delivered.epub", {"ch1": ["a b c"]})
    _try_write_fidelity_receipt(paths=book, output_path=out,
                                pass_kind="translate", bilingual_mode=True)
    assert not book.fidelity.exists()


def test_the_writer_never_raises_on_a_missing_half(book, tmp_path):
    """A receipt is for work already finished and paid for. Nothing here may
    touch the run."""
    missing = tmp_path / "nope.epub"
    _try_write_fidelity_receipt(paths=book, output_path=missing,
                                pass_kind="translate", bilingual_mode=False)
    assert not book.fidelity.exists()

    _build_epub(book.source, {"ch1": ["a"]})
    corrupt = tmp_path / "corrupt.epub"
    corrupt.write_bytes(b"not an epub at all")
    _try_write_fidelity_receipt(paths=book, output_path=corrupt,
                                pass_kind="translate", bilingual_mode=False)


def test_a_corrupt_existing_receipt_is_replaced_not_propagated(book, tmp_path):
    _build_epub(book.source, {"ch1": ["a <em>b</em> c"]})
    out = _build_epub(tmp_path / "delivered.epub", {"ch1": ["a b c"]})
    book.fidelity.write_text("{ this is not json", encoding="utf-8")
    _try_write_fidelity_receipt(paths=book, output_path=out,
                                pass_kind="translate", bilingual_mode=False)
    rec = json.loads(book.fidelity.read_text("utf-8"))
    assert set(rec) == {"translate"}


# ── Coupling ─────────────────────────────────────────────────────────────────


def test_the_frontend_category_list_matches_the_backend():
    """`FIDELITY_CATEGORIES` in main.ts orders the panel's rows and each entry
    needs its own i18n key. A category added here and not there would render by
    its raw key — legible, but not English — so the two lists are pinned to each
    other rather than left to drift."""
    ts = Path("src/main.ts").read_text(encoding="utf-8")
    start = ts.index("const FIDELITY_CATEGORIES = [")
    listed = [
        line.strip().strip('",')
        for line in ts[start:ts.index("] as const;", start)].splitlines()
        if line.strip().startswith('"')
    ]
    assert listed == list(CATEGORIES)


def test_every_category_has_a_label_and_a_tooltip():
    en = json.loads(Path("src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for cat in CATEGORIES:
        assert f"bookdetails.field.fidelity.{cat}" in en, cat
        assert f"bookdetails.field.fidelity.{cat}.title" in en, cat
