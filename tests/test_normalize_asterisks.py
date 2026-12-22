"""Tests for tools/normalize_asterisks_against_original.py.

Twelve cases covering classification, mutation, idempotency, and edge
cases. The two real-book checks (cases 12 and 17) run only when the
book pairs are named by environment variable, so the suite stays
runnable anywhere and no machine's paths or titles live in the repo
(D-610).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from lxml import etree

from app.asterisk_normalize import (
    Action,
    BookConvention,
    apply_decisions_to_paragraph,
    classify_paragraph,
    detect_book_convention,
    normalize_epub,
)
from app.epub_backend import Book, write_book, new_book, new_document, new_ncx, new_nav


_XHTML_NS = "http://www.w3.org/1999/xhtml"


def _p(xhtml_inner: str) -> etree._Element:
    """Parse a snippet as the inner of a single <p> in the XHTML namespace.
    Returns the <p> element directly so tests can pass it to classify/apply.
    """
    wrapped = f'<p xmlns="{_XHTML_NS}">{xhtml_inner}</p>'
    return etree.fromstring(wrapped)


def _full_text(p: etree._Element) -> str:
    return "".join(p.itertext())


def _has_italic_span_with(text: str, p: etree._Element) -> bool:
    """True iff p contains a <span class="i"> whose text equals `text`."""
    spans = p.xpath('.//x:span[@class="i"]', namespaces={"x": _XHTML_NS})
    return any(s.text == text for s in spans)


# ── 1. Hallucinated emphasis: original plain → strip ────────────────────────


def test_hallucinated_emphasis_stripped() -> None:
    """Original has plain text; translation has *samskaras*; expected
    behaviour: remove the asterisks, keep the word.
    """
    orig = _p("Vid födseln har vi inga samskaras alls.")
    trans = _p("Vid födseln har vi inga *samskaras* alls.")
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert len(decisions) == 1
    assert decisions[0].action is Action.STRIP

    apply_decisions_to_paragraph(trans, decisions)
    assert "*" not in _full_text(trans)
    assert "samskaras" in _full_text(trans)


# ── 2. Citation: original quotes → "..." ────────────────────────────────────


def test_quote_pair_becomes_straight_quotes() -> None:
    """Original has “The Quiet Harbour” (curly); translation has
    *Den stilla hamnen*. Expected: straight \"Den stilla hamnen\" (matches translate-
    pass convention of straight quotes throughout).
    """
    orig = _p("Han läste “The Quiet Harbour” som ung.")
    trans = _p("Han läste *Den stilla hamnen* som ung.")
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert len(decisions) == 1
    assert decisions[0].action is Action.WRAP_QUOTES

    apply_decisions_to_paragraph(trans, decisions)
    assert '*' not in _full_text(trans)
    assert '"Den stilla hamnen"' in _full_text(trans)


# ── 3. Italic: original <span class="i"> → preserved ────────────────────────


def test_italic_span_becomes_span_class_i() -> None:
    """Original has <span class="i">The Quiet Harbour</span> (book title);
    translation has *Den stilla hamnen*. Expected: <span class="i">Den stilla hamnen</span>.
    """
    orig = _p('Boken <span class="i">The Quiet Harbour</span> kom 1984.')
    trans = _p('Boken *Den stilla hamnen* kom 1984.')
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert len(decisions) == 1
    assert decisions[0].action is Action.WRAP_ITALIC

    apply_decisions_to_paragraph(trans, decisions)
    assert '*' not in _full_text(trans)
    assert _has_italic_span_with("Den stilla hamnen", trans)


# ── 4. Mixed with question mark: → quote (content heuristic) ────────────────


def test_mixed_with_question_uses_quote_heuristic() -> None:
    """Original has both italic and quotes (count mismatch with the one
    asterisk in translation), translation contains *Vem är du?*.
    Expected: '?' triggers WRAP_QUOTES via the content heuristic.
    """
    orig = _p(
        'Han funderade på <span class="i">existens</span> och frågade '
        '“Vad är meningen” och “Varför här”.'
    )
    trans = _p("Han frågade *Vem är du?* tyst.")
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert len(decisions) == 1
    # Counts: orig has 1 italic + 2 quotes = 3 markers; trans has 1 asterisk.
    # Step 2 mismatches → step 3 content heuristic → '?' present → quote.
    assert decisions[0].action is Action.WRAP_QUOTES
    apply_decisions_to_paragraph(trans, decisions)
    assert '"Vem är du?"' in _full_text(trans)


# ── 5. Mixed with short term (no verb): → italic (content heuristic) ────────


def test_mixed_with_short_term_uses_italic_heuristic() -> None:
    """Original has both italic and quotes; translation has *medvetande*
    (1 word, no '?' or '!'). Expected: WRAP_ITALIC by the 1-3-words rule.
    """
    orig = _p(
        'Han skrev om <span class="i">consciousness</span> och citerade '
        '“know thyself” och “cogito”.'
    )
    trans = _p("Han skrev om *medvetande* hela livet.")
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert len(decisions) == 1
    assert decisions[0].action is Action.WRAP_ITALIC
    apply_decisions_to_paragraph(trans, decisions)
    assert _has_italic_span_with("medvetande", trans)


# ── 6. Asterisks inside <code> are never touched ────────────────────────────


def test_asterisks_inside_code_block_are_skipped() -> None:
    """Defensive: literary EPUBs don't typically have <code>, but if a
    translation slipped one in, we must not rewrite asterisks that belong
    to actual code (e.g. C pointer syntax `int *p`).
    """
    orig = _p('Original with no markers.')
    trans = _p('Plain text and <code>int *p* = NULL</code> after.')
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    # The asterisks are inside <code>; classify must report zero pairs.
    assert decisions == []


# ── 7. Asterisks inside attributes are never touched ────────────────────────


def test_asterisks_inside_attributes_are_never_modified() -> None:
    """Asterisks inside an href or other attribute must never appear in
    text-node walks. The lxml text-node iteration excludes attributes
    by construction.
    """
    orig = _p('Plain.')
    trans = _p('Click <a href="http://x/*foo*">here</a> for more.')
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert decisions == []
    # And mutation must leave the href untouched.
    apply_decisions_to_paragraph(trans, decisions)
    raw = etree.tostring(trans, encoding="unicode")
    assert "*foo*" in raw, "href content was modified — text walk leaked into attributes"


# ── 8. Lone asterisk (not a pair) is left alone ─────────────────────────────


def test_lone_asterisk_left_in_place() -> None:
    """A single * with no closing partner is not a pair and must not be
    classified. Common cause: footnote markers (`See note*`).
    """
    orig = _p('Plain.')
    trans = _p('See note* below.')
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert decisions == []


# ── 9. Idempotence: second run is a no-op ───────────────────────────────────


def test_second_run_is_noop() -> None:
    """After a first run normalises everything, no asterisks should
    remain in actionable contexts, so a second run produces no decisions.
    """
    orig = _p('Original plain text without markers.')
    trans = _p('Translation with *hallucinated* emphasis.')
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    apply_decisions_to_paragraph(trans, decisions)
    assert "*" not in _full_text(trans)

    # Re-classify on the now-mutated paragraph.
    decisions_2 = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    assert decisions_2 == [], "second run produced decisions — not idempotent"


# ── 10. Structure mismatch → clear error, no write ──────────────────────────


def test_structural_paragraph_count_mismatch_aborts(tmp_path: Path) -> None:
    """If a chapter's paragraph count differs between original and
    translation, classify cannot align — top-level normalize_epub must
    surface a structural error and not write the output.
    """

    def make_book(paragraphs_xhtml: list[str], book_id: str) -> Book:
        b = new_book()
        b.set_identifier(book_id)
        b.set_title("Test")
        b.set_language("en")
        body = "\n".join(f"<p>{p}</p>" for p in paragraphs_xhtml)
        item = new_document(uid="ch1", file_name="ch1.xhtml", title="C1")
        item.content = (
            f'<html xmlns="{_XHTML_NS}"><head><title>C</title></head>'
            f'<body>{body}</body></html>'
        )
        b.add_item(item)
        b.spine = [item]
        b.toc = []
        b.add_item(new_ncx())
        b.add_item(new_nav())
        return b

    orig_path = tmp_path / "orig.epub"
    trans_path = tmp_path / "trans.epub"
    out_path = tmp_path / "out.epub"

    write_book(make_book(["A", "B", "C"], "orig-id"), orig_path)
    write_book(make_book(["A", "B"], "trans-id"), trans_path)

    report, mutated = normalize_epub(
        original_path=orig_path,
        translated_path=trans_path,
        apply=True,
        output_path=out_path,
    )
    assert report.structural_errors, "expected a structural error"
    assert "Paragraph count mismatch" in report.structural_errors[0]
    assert "ch1.xhtml" in report.structural_errors[0]
    # And the original-side / translated-side counts should be in the message.
    assert "3" in report.structural_errors[0]
    assert "2" in report.structural_errors[0]


# ── 11. Empty `**` → defensive log, leave alone ─────────────────────────────


def test_double_asterisk_is_logged_and_left_alone() -> None:
    """`**` (would-be Markdown bold) is empirically not present in
    the span-i reference book. Defensive: count it, emit a LEAVE_DOUBLE decision
    for reporting, do not modify the text.
    """
    orig = _p('Plain.')
    trans = _p("Skriva **fetstil** är inte vad vi vill ha.")
    # We invoke via normalize_epub-equivalent path by calling
    # _count_double_asterisks directly — classify_paragraph itself only
    # processes single-asterisk pairs.
    from app.asterisk_normalize import _count_double_asterisks
    assert _count_double_asterisks(trans) == 2, (
        "expected 2 ** runs (the '**' before and after 'fetstil')"
    )
    # The text must still contain ** after any pass — we never modify them.
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.xhtml", para_index=0)
    apply_decisions_to_paragraph(trans, decisions)
    assert "**fetstil**" in _full_text(trans)


# ── 12. Real span-i book (skipped unless the pair is named) ────────────


def _book_pair(prefix: str) -> tuple[Path, Path] | None:
    """`<prefix>_ORIGINAL` and `<prefix>_TRANSLATED`, if both exist.

    Real books are named by the environment, never by path in the repo
    (D-610): the original source EPUB and its translated (polished) output.
    """
    raw = [os.environ.get(f"{prefix}_{k}", "").strip()
           for k in ("ORIGINAL", "TRANSLATED")]
    if not all(raw):
        return None
    pair = tuple(Path(r).expanduser() for r in raw)
    return pair if all(q.is_file() for q in pair) else None  # type: ignore[return-value]


# An Adobe InDesign export: italic as <span class="i">, curly double quotes.
_SPAN_I_BOOK = _book_pair("LIBYX_ASTERISK_SPAN_I")


@pytest.mark.skipif(
    _SPAN_I_BOOK is None,
    reason="set LIBYX_ASTERISK_SPAN_I_ORIGINAL/_TRANSLATED to a real book pair",
)
def test_span_i_book_dry_run_distribution() -> None:
    """Empirical sanity check on the real book. Numbers don't have to
    match the prior 31/30/16/22 % split exactly — that was a manual
    classification with different boundaries — but a dramatic divergence
    (e.g., 100 % strip or 0 actionable) would indicate a regression.

    Loose bounds: at least 10 actionable decisions across strip + quotes
    + italic combined; review fraction below 50 %.
    """
    assert _SPAN_I_BOOK is not None
    report, _ = normalize_epub(
        original_path=_SPAN_I_BOOK[0],
        translated_path=_SPAN_I_BOOK[1],
        apply=False,
        output_path=None,
    )
    assert not report.structural_errors, (
        f"unexpected structural errors: {report.structural_errors}"
    )
    counts = {a: 0 for a in Action}
    for d in report.decisions:
        counts[d.action] += 1
    actionable = (
        counts[Action.STRIP] + counts[Action.WRAP_QUOTES] + counts[Action.WRAP_ITALIC]
    )
    total = actionable + counts[Action.REVIEW]
    assert actionable >= 10, (
        f"expected ≥10 actionable decisions on the span-i book; got {counts}"
    )
    if total:
        review_frac = counts[Action.REVIEW] / total
        assert review_frac < 0.50, (
            f"review fraction {review_frac:.0%} too high — heuristic likely "
            f"fails on most paragraphs (counts: {counts})"
        )


# ── 13-16. Multi-tag italic detection (regression on the em-book bug) ────────


def test_em_book_italic_detected_as_italic_marker() -> None:
    """An em-book uses <em> for italic, not <span class="i">. The pre-fix
    classifier missed this entirely → original_italic_count=0 → asterisks
    routed to "quotes" — silent regression that wrote fake quote marks
    where italic should have been. Verify <em> is now counted as italic.
    """
    orig = _p('Det är fel att <em>identifiera</em> sig med tankarna.')
    trans = _p('Det är fel att *identifiera* sig med tankarna.')
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.htm", para_index=0)
    assert len(decisions) == 1
    assert decisions[0].action is Action.WRAP_ITALIC, (
        f"<em> in original should be detected as italic; got {decisions[0].action}"
    )


def test_legacy_i_tag_detected_as_italic_marker() -> None:
    """Older typesetters use <i>. Same regression class as <em> — the
    classifier must recognise it.
    """
    orig = _p('She read <i>The Quiet Harbour</i> as a teen.')
    trans = _p('Hon läste *Den stilla hamnen* som tonåring.')
    decisions = classify_paragraph(orig, trans, chapter_file_name="ch1.htm", para_index=0)
    assert len(decisions) == 1
    assert decisions[0].action is Action.WRAP_ITALIC


def test_apply_uses_em_when_convention_is_em() -> None:
    """When the book's detected convention is <em>, mutating an asterisk
    pair into italic must produce <em>, not <span class="i">. Otherwise
    the polished EPUB has mixed italic conventions.
    """
    trans = _p('Hon läste *Den stilla hamnen* som tonåring.')
    # Build the decision by hand to bypass classify — this test isolates
    # the mutation step against a known, explicit decision list.
    from app.asterisk_normalize import AsteriskDecision
    decisions = [AsteriskDecision(
        action=Action.WRAP_ITALIC,
        content="Den stilla hamnen",
        para_index_in_chapter=0,
        chapter_file_name="ch1.htm",
        before_snippet="",
        after_snippet="",
        reason="test",
    )]
    apply_decisions_to_paragraph(trans, decisions, BookConvention(italic_tag="em"))
    # Output should have <em>, not <span class="i">
    serialised = etree.tostring(trans, encoding="unicode")
    assert "<em" in serialised, (
        f"expected <em> wrapping, got: {serialised[:200]}"
    )
    # And NOT <span class="i"> on the new element
    span_i_count = len(trans.xpath('.//x:span[@class="i"]', namespaces={"x": _XHTML_NS}))
    assert span_i_count == 0, (
        f"convention=em but mutation emitted <span class=\"i\">; full: {serialised}"
    )


def test_apply_uses_span_i_when_convention_default() -> None:
    """Backward-compat: callers that don't pass a convention still get
    <span class="i"> (matches the span-i book's convention and pre-fix
    test expectations).
    """
    trans = _p('Hon läste *Den stilla hamnen* som tonåring.')
    from app.asterisk_normalize import AsteriskDecision
    decisions = [AsteriskDecision(
        action=Action.WRAP_ITALIC,
        content="Den stilla hamnen",
        para_index_in_chapter=0,
        chapter_file_name="ch1.htm",
        before_snippet="",
        after_snippet="",
        reason="test",
    )]
    apply_decisions_to_paragraph(trans, decisions)  # no convention arg
    assert _has_italic_span_with("Den stilla hamnen", trans), (
        "default convention should still emit <span class=\"i\">"
    )


# ── 17. Real em-book end-to-end (regression on the bug a user found) ──────


_EM_BOOK = _book_pair("LIBYX_ASTERISK_EM")


@pytest.mark.skipif(
    _EM_BOOK is None,
    reason="set LIBYX_ASTERISK_EM_ORIGINAL/_TRANSLATED to a real book pair",
)
def test_em_book_classifies_as_italic() -> None:
    """The reference em-book uses <em> for italic (276 occurrences). The pre-fix
    classifier saw italic_count=0 and routed all 39 asterisks to
    quotes — silent regression. After fix: ≥30 italic decisions, near-zero
    quote decisions. Empirical baseline: 38 italic, 1 quote, 0 review.
    """
    assert _EM_BOOK is not None
    report, _ = normalize_epub(
        original_path=_EM_BOOK[0],
        translated_path=_EM_BOOK[1],
        apply=False,
        output_path=None,
    )
    assert not report.structural_errors, report.structural_errors
    counts = {a: 0 for a in Action}
    for d in report.decisions:
        counts[d.action] += 1
    # Convention should be <em>.
    assert report.convention is not None
    assert report.convention.italic_tag == "em", (
        f"em-book convention detection failed; got {report.convention}"
    )
    # Most asterisks should be classified as italic on this book.
    assert counts[Action.WRAP_ITALIC] >= 30, (
        f"expected ≥30 italic decisions on the em-book; got {counts}"
    )
    # And not as quotes (the pre-fix bug routed them all to quotes).
    assert counts[Action.WRAP_QUOTES] <= 5, (
        f"too many quote decisions on em-book — pre-fix regression suspected; got {counts}"
    )


# ── Regression: LEAVE_DOUBLE placeholder must not skip a real pair (L10) ─────

def test_leave_double_placeholder_does_not_skip_real_pair() -> None:
    """Regression (LOW L10, session 137): apply_decisions_to_paragraph must
    ignore the LEAVE_DOUBLE report placeholder when matching decisions to
    single-asterisk pairs. normalize_epub appends a LEAVE_DOUBLE entry to the
    decisions list whenever a `**` run is present (for reporting only). If apply
    counts it, a paragraph that has BOTH a real *foo* pair AND a `**` run trips
    the pair↔decision count guard and the whole paragraph is skipped — leaving
    the hallucinated asterisks visible in the output.
    """
    from app.asterisk_normalize import AsteriskDecision

    trans = _p("an emphasised *bar* word")
    decisions = classify_paragraph(
        _p("an emphasised bar word"), trans,
        chapter_file_name="ch1.xhtml", para_index=0,
    )
    assert len(decisions) == 1 and decisions[0].action is Action.STRIP
    # Exactly what normalize_epub appends for a `**` run (report-only).
    decisions.append(AsteriskDecision(
        action=Action.LEAVE_DOUBLE,
        content="**",
        para_index_in_chapter=0,
        chapter_file_name="ch1.xhtml",
        before_snippet="",
        after_snippet="",
        reason="`**` run (report-only placeholder)",
    ))

    apply_decisions_to_paragraph(trans, decisions)
    assert "*" not in _full_text(trans)   # the real pair WAS normalized
    assert "bar" in _full_text(trans)
