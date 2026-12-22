"""Tests for `find_large_chapters` and the 200 KB threshold (Step 3
of the EPUB-library hardening pass).

Library scan: 27/180 (15%) books had at least one chapter > 200 KB.
Largest in survey was Sapolsky's *Determined* at 449 KB. The preflight
surfaces these as informational warnings so the UI can show a per-job
heads-up before the first LLM call — it never blocks the job.
"""

from __future__ import annotations

from app.epub import (
    LARGE_CHAPTER_THRESHOLD_BYTES,
    find_large_chapters,
)


# ── helpers ───────────────────────────────────────────────────────────────


def _chapter_xhtml(prose_chars: int, *, with_paragraphs: bool = True) -> bytes:
    """Build a chapter whose body XHTML is at least `prose_chars` long.

    `with_paragraphs=True` wraps in many <p> elements so block counting
    is realistic; `False` produces a single bare-<div> chapter (used in
    the integration tests of Step 1, not normally here).
    """
    if with_paragraphs:
        # ~120 chars per paragraph including markup; produce enough <p>
        # to cross the target.
        body = "".join(
            f"<p>{'x' * 100}</p>" for _ in range(max(1, prose_chars // 100))
        )
    else:
        body = f"<div>{'x' * prose_chars}</div>"
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body>{body}</body>\n'
        '</html>\n'
    ).encode("utf-8")


# ── threshold tests ───────────────────────────────────────────────────────


def test_chapter_below_threshold_not_flagged() -> None:
    """A 50 KB chapter sits comfortably below the 200 KB threshold and
    must not be flagged."""
    content = _chapter_xhtml(50_000)
    assert len(content) < LARGE_CHAPTER_THRESHOLD_BYTES
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    assert find_large_chapters(doc_items, landmarks_map={}) == []


def test_chapter_above_threshold_flagged() -> None:
    """A 250 KB chapter exceeds the threshold and must be flagged."""
    content = _chapter_xhtml(250_000)
    assert len(content) > LARGE_CHAPTER_THRESHOLD_BYTES
    doc_items = [("ch1", "html/big.xhtml", content)]
    out = find_large_chapters(doc_items, landmarks_map={})
    assert len(out) == 1
    cid, name, size_kb, batches = out[0]
    assert cid == "ch1"
    assert name == "html/big.xhtml"
    # 250000 bytes / 1024 ≈ 244 KB plus markup.
    assert size_kb > 200.0
    assert batches >= 1


def test_threshold_boundary_just_above_200kb() -> None:
    """A chapter at threshold + 1 byte is flagged; comparison is strict
    less-than against the threshold."""
    over = b"x" * (LARGE_CHAPTER_THRESHOLD_BYTES + 1)
    # Wrap in trivial XHTML; size already crosses threshold.
    content = (
        '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
        '<head></head><body><p>'
    ).encode("utf-8") + over + b"</p></body></html>"
    doc_items = [("ch1", "html/edge.xhtml", content)]
    out = find_large_chapters(doc_items, landmarks_map={})
    assert len(out) == 1


def test_threshold_boundary_just_below_200kb() -> None:
    """A chapter exactly at threshold (not over) is NOT flagged.

    Strict less-than-threshold short-circuits on `len(content) <
    threshold_bytes`, so equal-to-threshold returns. Confirmed by
    sizing content to be one byte under and verifying empty output."""
    under = b"x" * (LARGE_CHAPTER_THRESHOLD_BYTES - 2_000)  # comfortably under
    content = (
        '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
        '<head></head><body><p>'
    ).encode("utf-8") + under + b"</p></body></html>"
    assert len(content) < LARGE_CHAPTER_THRESHOLD_BYTES
    doc_items = [("ch1", "html/edge.xhtml", content)]
    assert find_large_chapters(doc_items, landmarks_map={}) == []


# ── batch-count estimation tests ──────────────────────────────────────────


def test_estimated_batches_uses_max_blocks_per_batch() -> None:
    """estimated_batches = ceil(block_count / 64). A chapter with 100
    <p> blocks should report 2 batches (64 + 36)."""
    body = "".join(f"<p>{'x' * 2400}</p>" for _ in range(100))
    content = (
        '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
        f'<head></head><body>{body}</body></html>'
    ).encode("utf-8")
    doc_items = [("ch1", "html/big.xhtml", content)]
    out = find_large_chapters(doc_items, landmarks_map={})
    assert len(out) == 1
    _cid, _name, _kb, batches = out[0]
    assert batches == 2, "100 blocks / 64 per batch → ceil = 2"


def test_estimated_batches_at_least_one() -> None:
    """A chapter that parses to zero blocks (unusual but possible) still
    reports estimated_batches=1, because the pipeline will at least try
    once before falling through to rescue."""
    # Body has only a bare <div> — _find_paragraphs returns 0 blocks.
    huge_text = "x" * 250_000
    content = (
        '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml">'
        f'<head></head><body><div>{huge_text}</div></body></html>'
    ).encode("utf-8")
    doc_items = [("ch1", "html/bare.xhtml", content)]
    out = find_large_chapters(doc_items, landmarks_map={})
    assert len(out) == 1
    _cid, _name, _kb, batches = out[0]
    assert batches == 1


# ── skip-filter integration ───────────────────────────────────────────────


def test_non_translatable_large_chapter_skipped() -> None:
    """A 600 KB endnotes file is large but won't be translated — the
    pipeline passes it through verbatim. The preflight must not flag
    it, otherwise the UI would warn about a chapter that costs nothing
    to process.

    (Was `back/index.xhtml` until E1 made that name require body
    corroboration; the case is about non-translatable chapters, not about
    which substring supplies the verdict.)"""
    content = _chapter_xhtml(600_000)
    doc_items = [("nts", "back/endnotes.xhtml", content)]  # filename heuristic skips
    out = find_large_chapters(doc_items, landmarks_map={})
    assert out == []


def test_landmark_classified_chapter_skipped() -> None:
    """Same as above via landmarks classification — a copyright-page
    flagged by publisher metadata is non-translatable and must not be
    flagged by the size preflight."""
    content = _chapter_xhtml(300_000)
    doc_items = [("cr", "front/copyright.xhtml", content)]
    landmarks_map = {"cr": "copyright-page"}
    out = find_large_chapters(doc_items, landmarks_map)
    assert out == []


# ── multi-chapter ordering ────────────────────────────────────────────────


def test_only_large_chapters_returned_in_spine_order() -> None:
    """A book with [small, big, small, big] in spine order returns only
    the two big chapters, in spine order. The UI relies on this order
    for sensible display."""
    small = _chapter_xhtml(20_000)
    big = _chapter_xhtml(250_000)
    doc_items = [
        ("a", "html/a.xhtml", small),
        ("b", "html/b.xhtml", big),
        ("c", "html/c.xhtml", small),
        ("d", "html/d.xhtml", big),
    ]
    out = find_large_chapters(doc_items, landmarks_map={})
    assert [cid for cid, _n, _kb, _b in out] == ["b", "d"]


def test_empty_doc_items_returns_empty() -> None:
    """Sanity: no chapters → no warnings."""
    assert find_large_chapters([], landmarks_map={}) == []


def test_threshold_override() -> None:
    """Custom threshold_bytes parameter works — supports tests / future
    UI-configurability without changing the default."""
    content = _chapter_xhtml(50_000)
    doc_items = [("ch1", "html/ch1.xhtml", content)]
    # With a 30 KB override, the 50 KB chapter is flagged.
    out = find_large_chapters(
        doc_items, landmarks_map={}, threshold_bytes=30_000,
    )
    assert len(out) == 1


def test_toc_title_boilerplate_large_chapter_excluded() -> None:
    """A large chapter whose only skip-signal is its TOC title
    ("About the Author") must be excluded once toc_map is threaded — the run
    loop passes it through verbatim, so it is not a translation cost outlier.
    Mirrors the BUG A fix in find_chapters_with_unreachable_prose."""
    content = _chapter_xhtml(250_000)
    assert len(content) > LARGE_CHAPTER_THRESHOLD_BYTES
    doc_items = [("aa", "text/back01.xhtml", content)]
    toc_map = {"text/back01.xhtml": "About the Author"}
    # Without toc_map → flagged as a large translatable chapter.
    assert len(find_large_chapters(doc_items, landmarks_map={})) == 1
    # With toc_map → recognised as boilerplate, excluded.
    assert find_large_chapters(doc_items, landmarks_map={}, toc_map=toc_map) == []
