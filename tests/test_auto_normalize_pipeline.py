"""Pipeline-integration tests for the auto-normalisation step.

These verify:
  - `_try_normalize_asterisks` returns the right shape on each path
    (success, skipped-no-source, structural error, exception)
  - `_post_normalize_finalise` updates run_stats and re-renders the
    colophon when normalisation produced any colophon-relevant change
  - The colophon row renders the three documented states correctly
  - Auto-mode (REVIEW → STRIP) is wired through and tracked separately
  - Regression fixtures: round-trip backfill across three markup
    conventions (<span class="i">, <em>, <i>) produces the expected
    output

Programmatically-built EPUBs keep the suite portable — no checked-in
binary fixtures.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from app.epub_backend import documents, read_book, new_book, new_document, new_ncx, new_nav, TocLink
from lxml import etree

from app.asterisk_normalize import (
    Action,
    BookConvention,
    apply_decisions_to_paragraph,
    classify_paragraph,
    normalize_epub,
)
from app.colophon import _build_normalisation_row, _get_l10n

_L10N = _get_l10n("English")
from app.epub import epub_safe_write
from app.jobs import _post_normalize_finalise, _try_normalize_asterisks


_XHTML_NS = "http://www.w3.org/1999/xhtml"


# ── Builder helpers ─────────────────────────────────────────────────────────


def _make_chapter_xhtml(paragraphs: list[str]) -> str:
    """Build a tiny XHTML chapter with the given paragraphs (each is the
    inner-HTML of one <p>). Wraps in proper xmlns declarations.
    """
    body = "\n".join(f'<p class="p">{p}</p>' for p in paragraphs)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE html>\n'
        f'<html xmlns="{_XHTML_NS}"><head><title>C1</title></head>'
        f'<body>{body}</body></html>'
    )


def _build_epub(tmp_path: Path, name: str, paragraphs: list[str]) -> Path:
    """Write a minimal one-chapter EPUB to disk. Returns the file path."""
    book = new_book()
    book.set_identifier(f"id-{name}")
    book.set_title(name)
    book.set_language("en")
    item = new_document(
        uid="ch1",
        file_name="ch1.xhtml",
        title="Chapter 1",
        lang="en",
    )
    item.set_content(_make_chapter_xhtml(paragraphs).encode("utf-8"))
    book.add_item(item)
    book.spine = [item]
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.toc = [TocLink("ch1.xhtml", "Chapter 1", uid="ch1-link")]
    out = tmp_path / f"{name}.epub"
    epub_safe_write(book, out)
    return out


def _read_paragraphs(epub_path: Path) -> list[str]:
    """Read back the first chapter's <p> inner-HTML for assertions."""
    book = read_book(epub_path, ignore_ncx=True)
    for item in documents(book):
        if item.file_name == "ch1.xhtml":
            data = item.get_content()
            root = etree.fromstring(data)
            paras = root.xpath("//x:p", namespaces={"x": _XHTML_NS})
            inners = []
            for p in paras:
                s = etree.tostring(p, encoding="unicode", method="html")
                # Strip outer <p ...> wrapper for cleaner comparisons.
                s = re.sub(r'\s+xmlns(:[\w-]+)?="[^"]+"', "", s)
                inners.append(s)
            return inners
    return []


# ── 1. _try_normalize_asterisks — return shape on each path ────────────────


def test_try_normalize_skipped_when_no_original(tmp_path: Path) -> None:
    """Standalone polish path: original_path=None → returns
    skipped='no_original_available'. Job pipeline shows the colophon row.
    """
    out = _build_epub(tmp_path, "test", ['Plain *text* here.'])
    result = _try_normalize_asterisks(original_path=None, output_path=out)
    assert result["skipped"] == "no_original_available"
    assert result["applied"] is False
    assert result["count"] == 0
    assert result["warning"] is None


def test_try_normalize_applied_on_simple_pair(tmp_path: Path) -> None:
    """Source has plain text; translation has *word* → strip the asterisks.
    Verifies the success path returns count > 0 and a mutated_book.
    """
    src = _build_epub(tmp_path, "src", ['I tried meditation last week.'])
    trans = _build_epub(tmp_path, "trans", ['Jag testade *meditation* förra veckan.'])
    result = _try_normalize_asterisks(original_path=src, output_path=trans)
    assert result["applied"] is True
    assert result["count"] == 1
    assert result["warning"] is None
    assert result["skipped"] is None


def test_try_normalize_warning_on_structural_mismatch(tmp_path: Path) -> None:
    """Different paragraph counts in original vs translated → structural
    error → warning string, no apply, output untouched.
    """
    src = _build_epub(tmp_path, "src", ['One.', 'Two.'])
    trans = _build_epub(tmp_path, "trans", ['Ett *ord*.'])  # only 1 para
    result = _try_normalize_asterisks(original_path=src, output_path=trans)
    assert result["applied"] is False
    assert result["warning"] is not None
    assert "Paragraph count mismatch" in result["warning"]


def test_try_normalize_swallows_unexpected_exceptions(tmp_path: Path, monkeypatch) -> None:
    """If normalize_epub raises (corrupt EPUB, OOM, bad lxml state), the
    helper logs and returns a warning — pipeline continues with the
    non-normalised EPUB on disk.
    """
    src = _build_epub(tmp_path, "src", ['Plain.'])
    trans = _build_epub(tmp_path, "trans", ['Plain.'])

    def boom(**kwargs):
        raise RuntimeError("synthetic failure for test")

    monkeypatch.setattr("app.asterisk_normalize.normalize_epub", boom)
    result = _try_normalize_asterisks(original_path=src, output_path=trans)
    assert result["applied"] is False
    assert "synthetic failure for test" in (result["warning"] or "")


# ── 2. Colophon-row renderer ────────────────────────────────────────────────


def test_colophon_row_count_positive() -> None:
    stats = {"asterisks_normalised": 38}
    row = _build_normalisation_row(stats, None, _L10N)
    assert row is not None and "Auto-normalization" in row[0]
    assert "38 asterisks" in row[1]


def test_colophon_row_warning() -> None:
    stats = {"normalisation_warning": "synthetic"}
    row = _build_normalisation_row(stats, None, _L10N)
    assert row is not None
    assert "failed" in row[1]


def test_colophon_row_skipped_no_source() -> None:
    stats = {"normalisation_skipped": "no_original_available"}
    row = _build_normalisation_row(None, stats, _L10N)  # polish-side passes via polish_stats
    assert row is not None
    assert "skipped" in row[1]


def test_colophon_row_silent_on_clean_no_op() -> None:
    """count=0, no warning, no skip → no row rendered. The colophon
    shouldn't show 'Auto-normalization: 0 asterisks' on every clean
    translation.
    """
    stats = {"asterisks_normalised": 0}
    assert _build_normalisation_row(stats, None, _L10N) is None
    # Empty dict
    assert _build_normalisation_row({}, None, _L10N) is None
    # Both None
    assert _build_normalisation_row(None, None, _L10N) is None


def test_colophon_row_polish_state_takes_precedence() -> None:
    """Pipeline idempotency: when both translate and polish ran, the row
    reflects the MOST RECENT pass (polish). Otherwise a translate-pass
    success would mask a polish-pass warning.
    """
    translate_stats = {"asterisks_normalised": 5}
    polish_stats = {"normalisation_warning": "polish failed"}
    row = _build_normalisation_row(translate_stats, polish_stats, _L10N)
    assert row is not None
    assert "failed" in row[1]


# ── 3. Auto-mode REVIEW → STRIP ─────────────────────────────────────────────


def test_auto_mode_promotes_review_to_strip() -> None:
    """Counts mismatch + content-heuristic returning REVIEW → with
    auto_mode=True, that pair becomes STRIP with a distinct reason.
    Manual CLI mode (auto_mode=False) keeps REVIEW.
    """
    # Build a paragraph where heuristics conflict (mixed orig + content
    # that's neither short nor question/exclamation — falls through to
    # default REVIEW). The content-heuristic returns REVIEW only when the
    # content is empty/whitespace; for the 1-3-word/4+-word rules to land
    # on REVIEW, the content must be truly ambiguous. Empty content is the
    # cleanest trigger but we filter empty pairs upstream — so build a
    # case where word_count == 0 (only whitespace inside *  *).
    # That's a degenerate edge case; instead, force REVIEW by using a
    # non-stripped-empty pattern. Simulate via a content-heuristic that
    # would return REVIEW.
    from app.asterisk_normalize import _content_heuristic
    # Sanity: empty/whitespace returns REVIEW
    assert _content_heuristic("   ") is Action.REVIEW

    # Build a fake "pair where content_heuristic returns REVIEW" by
    # using the lower-level path directly — call classify_paragraph on
    # a paragraph where original has both italic+quotes and translation
    # has an asterisk pair whose content-heuristic returns REVIEW.
    orig = etree.fromstring(
        f'<p xmlns="{_XHTML_NS}">'
        f'Mixed: <em>foo</em> and "bar" and "baz".'
        f'</p>'
    )
    # Translation has an extra asterisk pair so counts mismatch (3 markers
    # in orig but 1 asterisk pair in trans → falls to step 3).
    # Whitespace-only content is one of the few cases _content_heuristic
    # returns REVIEW. To create a whitespace-only pair, we emit `* *`.
    # But the asterisk-pair regex requires non-empty content (`[^*\n]+?`),
    # which matches single space. The pair-detector's strip-check filters
    # whitespace-only out. So we need a different REVIEW trigger.
    # Easier: monkeypatch _content_heuristic to return REVIEW deterministically
    # for the test content "amb".
    import app.asterisk_normalize as an
    real_heuristic = an._content_heuristic
    def force_review(content: str) -> Action:
        if content == "amb":
            return Action.REVIEW
        return real_heuristic(content)

    trans = etree.fromstring(
        f'<p xmlns="{_XHTML_NS}">Övers: *amb* fortsätter.</p>'
    )
    try:
        an._content_heuristic = force_review
        # Manual mode: REVIEW stays REVIEW
        decisions_manual = classify_paragraph(
            orig, trans, chapter_file_name="ch.xhtml", para_index=0,
            auto_mode=False,
        )
        assert len(decisions_manual) == 1
        assert decisions_manual[0].action is Action.REVIEW

        # Auto mode: REVIEW → STRIP, with distinct reason
        decisions_auto = classify_paragraph(
            orig, trans, chapter_file_name="ch.xhtml", para_index=0,
            auto_mode=True,
        )
        assert len(decisions_auto) == 1
        assert decisions_auto[0].action is Action.STRIP
        assert "auto-fallback" in decisions_auto[0].reason
    finally:
        an._content_heuristic = real_heuristic


# ── 4. Regression fixtures — three markup conventions, end-to-end ──────────


def test_regression_span_i_book_round_trip(tmp_path: Path) -> None:
    """Living-Unmoored convention: original uses <span class="i">.
    Output should also use <span class="i">.
    """
    src = _build_epub(tmp_path, "src", [
        'She read <span class="i">Be Here Now</span> as a teen.',
        'Plain paragraph with no markup.',
    ])
    trans = _build_epub(tmp_path, "trans", [
        'Hon läste *Var Här Nu* som tonåring.',
        'Plain *meditation* paragraph.',
    ])
    out = tmp_path / "trans_normalized.epub"
    report, mutated = normalize_epub(
        original_path=src, translated_path=trans, apply=True,
        output_path=out, auto_mode=True,
    )
    assert report.convention.italic_tag == "span_i"
    epub_safe_write(mutated, out)
    paras = _read_paragraphs(out)
    # Para 0: italic preserved as span class="i"
    assert 'class="i"' in paras[0] or '<span class="i">' in paras[0]
    assert 'Var Här Nu' in paras[0]
    assert '*' not in paras[0]
    # Para 1: hallucinated emphasis stripped to plain
    assert '*' not in paras[1]
    assert 'meditation' in paras[1]


def test_regression_em_book_round_trip(tmp_path: Path) -> None:
    """Awareness convention: original uses <em>. Output should also use <em>."""
    src = _build_epub(tmp_path, "src", [
        'You must <em>identify</em> the problem first.',
        'Plain paragraph with samskaras.',
    ])
    trans = _build_epub(tmp_path, "trans", [
        'Du måste *identifiera* problemet först.',
        'Plain paragraph with *samskaras*.',
    ])
    out = tmp_path / "trans_normalized.epub"
    report, mutated = normalize_epub(
        original_path=src, translated_path=trans, apply=True,
        output_path=out, auto_mode=True,
    )
    assert report.convention.italic_tag == "em"
    epub_safe_write(mutated, out)
    paras = _read_paragraphs(out)
    assert "<em>" in paras[0]
    assert "identifiera" in paras[0]
    assert '*' not in paras[0]
    # Para 1: original is plain → strip the asterisks
    assert '*' not in paras[1]
    assert 'samskaras' in paras[1]
    # No <span class="i"> pollution
    assert 'class="i"' not in paras[0]


def test_regression_legacy_i_book_round_trip(tmp_path: Path) -> None:
    """Legacy typesetter convention: original uses <i>. Output should
    use <i>.
    """
    src = _build_epub(tmp_path, "src", [
        'The book <i>The Tao Te Ching</i> changed me.',
    ])
    trans = _build_epub(tmp_path, "trans", [
        'Boken *Tao Te Ching* förändrade mig.',
    ])
    out = tmp_path / "trans_normalized.epub"
    report, mutated = normalize_epub(
        original_path=src, translated_path=trans, apply=True,
        output_path=out, auto_mode=True,
    )
    assert report.convention.italic_tag == "i"
    epub_safe_write(mutated, out)
    paras = _read_paragraphs(out)
    assert "<i>" in paras[0]
    assert "Tao Te Ching" in paras[0]
    assert '*' not in paras[0]
    assert 'class="i"' not in paras[0]
    assert "<em>" not in paras[0]


# ── 5. _post_normalize_finalise — colophon update happens correctly ─────────


def test_post_normalize_finalise_no_op_when_clean(tmp_path: Path) -> None:
    """count=0, no warning, no skip → returns None, no second write."""
    src = _build_epub(tmp_path, "src", ['Plain.'])
    trans = _build_epub(tmp_path, "trans", ['Plain.'])
    norm_result = _try_normalize_asterisks(original_path=src, output_path=trans)
    # Build minimal stats dict
    stats = {"kind": "translate", "model": "x", "started_at": 1, "finished_at": 2}
    # Stub paths via a duck-typed object. `source` is consumed by the
    # head-reinjection step after epub_safe_write.
    class _Paths:
        epub_id = "test"
        root = tmp_path
        source = src
    updated = _post_normalize_finalise(
        paths=_Paths(),
        output_path=trans,
        target_language="svenska",
        translate_stats=stats,
        polish_stats=None,
        norm_result=norm_result,
    )
    assert updated is None, "no colophon-relevant change → finalise must be a no-op"


def test_post_normalize_finalise_records_warning(tmp_path: Path) -> None:
    """Warning case: finalise updates the stats dict with the warning so
    the colophon's auto-normalisering row renders 'misslyckades'."""
    src = _build_epub(tmp_path, "src", ['Plain.'])
    trans = _build_epub(tmp_path, "trans", ['Plain.'])
    norm_result = {
        "applied": False, "count": 0,
        "warning": "synthetic", "skipped": None,
        "auto_stripped_review": [], "mutated_book": None,
    }
    stats = {"kind": "translate"}
    class _Paths:
        epub_id = "test"
        root = tmp_path
        source = src
    updated = _post_normalize_finalise(
        paths=_Paths(),
        output_path=trans,
        target_language="svenska",
        translate_stats=stats,
        polish_stats=None,
        norm_result=norm_result,
    )
    assert updated is not None
    assert updated["normalisation_warning"] == "synthetic"
