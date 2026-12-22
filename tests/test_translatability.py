"""Tests for app.translatability — the drop-time structural assessment.

The pure `assess_book` aggregates the five load-time signals Libyx already
computes into one green/yellow/red verdict. These tests drive it with
synthetic `doc_items` (same convention as test_preflight_*), so no real EPUB
files are needed.

See docs/TRANSLATABILITY_ASSESSMENT_INVESTIGATION.md.
"""

from __future__ import annotations

from app.epub_backend import write_book, new_book, new_document, new_ncx, new_nav, documents


from app.epub import LARGE_CHAPTER_THRESHOLD_BYTES, safe_read_epub
from app.translatability import (
    SEVERITY_RED,
    SEVERITY_YELLOW,
    Signal,
    TranslatabilityReport,
    assess_book,
    assess_polishable_book,
    polish_translatable_chars,
)


# ── helpers ───────────────────────────────────────────────────────────────


def _xhtml(body: str, *, title: str = "Stub") -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        f'<head><title>{title}</title></head>\n'
        f'<body>{body}</body>\n'
        '</html>\n'
    ).encode("utf-8")


def _prose(paragraphs: int = 5, *, chars_each: int = 200) -> bytes:
    body = "".join(f"<p>{'x' * chars_each}</p>" for _ in range(paragraphs))
    return _xhtml(body)


def _big_prose(target_bytes: int = 250_000) -> bytes:
    body = "".join(f"<p>{'x' * 100}</p>" for _ in range(target_bytes // 100))
    return _xhtml(body)


def _signal(report: TranslatabilityReport, key: str) -> Signal | None:
    return next((s for s in report.signals if s.key == key), None)


# ── green path ────────────────────────────────────────────────────────────


def test_clean_book_is_green() -> None:
    doc_items = [
        ("c1", "text/ch1.xhtml", _prose()),
        ("c2", "text/ch2.xhtml", _prose()),
    ]
    report = assess_book(doc_items, landmarks_map={})
    assert report.verdict == "green"
    assert report.signals == ()
    assert report.n_chapters == 2
    assert report.n_translatable == 2
    assert not report.is_blocking


# ── red signals ───────────────────────────────────────────────────────────


def test_empty_book_is_red() -> None:
    report = assess_book([], landmarks_map={})
    assert report.verdict == SEVERITY_RED
    assert report.is_blocking
    assert _signal(report, "empty_book") is not None
    assert report.n_chapters == 0
    assert report.total_bytes == 0


def test_all_chapters_skipped_is_red() -> None:
    # Filenames the classification heuristic treats as non-translatable.
    doc_items = [
        ("cov", "cover.xhtml", _xhtml("<p>cover</p>")),
        # endnotes, not index: a bare "index" in the basename stopped being
        # sufficient on its own in E1 (it was skipping real prose).
        ("nts", "back/endnotes.xhtml", _prose()),
    ]
    landmarks_map = {"cov": "cover"}
    report = assess_book(doc_items, landmarks_map)
    assert report.verdict == SEVERITY_RED
    assert _signal(report, "all_chapters_skipped") is not None
    assert report.n_translatable == 0


# A code-shaped <pre> is what stays unreachable after D-563: the stranded-run
# wrapper reconstructs paragraphs from a <pre> only when it reads as prose, and
# "x=" is half symbols. (Loose <section> prose — the fixture here before D-563 —
# is now wrapped and reachable; see test_loose_section_prose_is_reachable.)
def _code_pre(n_chars: int) -> str:
    return f"<pre>{('x=' * (n_chars // 2 + 1))[:n_chars]}</pre>"


def test_unreachable_prose_is_red() -> None:
    # ≥500 chars of body text but zero translatable blocks. NB: a bare <div> is
    # NO LONGER unreachable — _find_paragraphs now treats leaf text-divs as
    # blocks (see test_bare_div_prose_is_reachable) — and neither is loose
    # <section> prose since D-563. A chapter that is one code listing is.
    doc_items = [("c1", "text/ch1.xhtml", _xhtml(_code_pre(8000)))]
    report = assess_book(doc_items, landmarks_map={})
    assert report.verdict == SEVERITY_RED
    sig = _signal(report, "unreachable_prose")
    assert sig is not None
    assert sig.severity == SEVERITY_RED
    assert len(sig.chapters) == 1
    assert sig.chapters[0].chapter_id == "c1"


def test_loose_section_prose_is_reachable() -> None:
    # D-563: text that sits in no block — loose in <section>, between two
    # paragraphs, above a nested list — is wrapped in an inline span by
    # `app.stranded_runs` before either selector runs, so a book built that
    # way is translated rather than refused.
    doc_items = [("c1", "text/ch1.xhtml", _xhtml(f"<section>{'x' * 8000}</section>"))]
    report = assess_book(doc_items, landmarks_map={})
    assert _signal(report, "unreachable_prose") is None


def test_bare_div_prose_is_reachable() -> None:
    # Regression lock: some publisher EPUBs put all body prose in <div> with no
    # <p>. _find_paragraphs now treats leaf text-divs as translatable blocks, so
    # such a book must NOT be flagged as unreachable (it translates + polishes
    # fine). Before the div fix this was a false RED / silent no-op polish.
    doc_items = [("c1", "text/ch1.xhtml", _xhtml(f"<div>{'x' * 8000}</div>"))]
    report = assess_book(doc_items, landmarks_map={})
    assert _signal(report, "unreachable_prose") is None


# ── yellow signals ────────────────────────────────────────────────────────


def test_large_chapter_is_yellow() -> None:
    doc_items = [
        ("c1", "text/ch1.xhtml", _prose()),
        ("big", "text/big.xhtml", _big_prose()),
    ]
    assert len(doc_items[1][2]) > LARGE_CHAPTER_THRESHOLD_BYTES
    report = assess_book(doc_items, landmarks_map={})
    assert report.verdict == SEVERITY_YELLOW
    sig = _signal(report, "large_chapters")
    assert sig is not None
    assert sig.severity == SEVERITY_YELLOW
    assert sig.chapters[0].chapter_id == "big"
    assert not report.is_blocking  # yellow never blocks


def test_fixed_layout_is_yellow() -> None:
    doc_items = [("c1", "text/ch1.xhtml", _prose())]
    report = assess_book(doc_items, landmarks_map={}, fixed_layout=True)
    assert report.verdict == SEVERITY_YELLOW
    assert _signal(report, "fixed_layout") is not None


# ── verdict precedence ────────────────────────────────────────────────────


def test_red_outranks_yellow() -> None:
    # A book that is both large (yellow) and has unreachable prose (red).
    # A code-shaped <pre> is genuinely unreachable; a bare <div> is not.
    big_bare = _xhtml(_code_pre(250_000))
    doc_items = [("c1", "text/ch1.xhtml", big_bare)]
    report = assess_book(doc_items, landmarks_map={})
    keys = {s.key for s in report.signals}
    assert "unreachable_prose" in keys
    assert report.verdict == SEVERITY_RED  # red wins even though yellow present


# ── serialization ─────────────────────────────────────────────────────────


def test_to_dict_is_json_shaped() -> None:
    doc_items = [("big", "text/big.xhtml", _big_prose())]
    report = assess_book(doc_items, landmarks_map={})
    d = report.to_dict()
    assert set(d) == {
        "verdict", "signals", "n_chapters", "n_translatable", "total_bytes",
        "required_output_tokens", "proper_noun_estimate", "nonprose_ratio",
        "note_ref_count", "glossary_coverage", "batch_reachable_ratio",
        "cover_data_url", "author", "chapters",
        "is_monolith", "monolith_boundaries", "monolith_ids",
        "monolith_confidence", "monolith_confidence_reason",
        "monolith_confidence_reason_key", "monolith_confidence_reason_params",
        "term_pass_slices",
    }
    assert isinstance(d["chapters"], list)
    # Only assess_epub fills it — it needs the open EpubBook to slice. assess_book
    # is handed doc_items and has no book, so None here is the honest answer and
    # the frontend falls back to its own arithmetic.
    assert d["term_pass_slices"] is None
    assert set(d["chapters"][0]) == {
        "ids", "label", "order", "default_skip", "skip_reason", "section",
        "part", "chars", "preview", "words",
        # Prior-run outcome. Present but None here: assess_book was called
        # without chapter_states, which is the fresh-drop path.
        "prior_state", "unchanged_blocks", "total_blocks",
    }
    assert d["chapters"][0]["prior_state"] is None
    # assess_book leaves the cover unset — only assess_epub (EPUB-path entry) fills it.
    assert d["cover_data_url"] is None
    assert isinstance(d["signals"], list)
    sig = d["signals"][0]
    assert set(sig) == {
        "key", "severity", "title", "detail",
        "title_key", "detail_key", "params", "chapters",
    }
    assert isinstance(sig["chapters"], list)
    assert set(sig["chapters"][0]) == {
        "chapter_id", "name", "detail", "detail_key", "detail_params",
    }
    # Round-trips through json without error.
    import json
    json.dumps(d)


# ── required_output_tokens (model-fit input) ──────────────────────────────


def test_required_output_tokens_zero_for_empty_and_tiny() -> None:
    # Empty book → 0.
    assert assess_book([], landmarks_map={}).required_output_tokens == 0
    # A couple of short paragraphs → a small, non-alarming figure well under
    # every model's cap.
    doc_items = [("c1", "text/ch1.xhtml", _prose(paragraphs=3, chars_each=120))]
    report = assess_book(doc_items, landmarks_map={})
    assert 0 < report.required_output_tokens < 5_000


def test_required_output_tokens_driven_by_largest_single_block() -> None:
    # Post-D-146 the truncation metric is the largest SINGLE block: a chapter of
    # many blocks is split by size and can't truncate, but one oversized block
    # can't be split and drives the figure up where a low-cap model is at risk.
    body = f"<p>{'x' * 90_000}</p>"
    doc_items = [("big", "text/big.xhtml", _xhtml(body))]
    report = assess_book(doc_items, landmarks_map={})
    assert report.required_output_tokens > 10_000


def test_required_output_tokens_many_medium_blocks_not_flagged() -> None:
    # D-146 regression: a dense chapter of many MEDIUM blocks is no longer a
    # truncation risk — the size-aware split keeps each sub-batch under the cap,
    # so the metric stays small (driven by one block, not 64 summed). Pre-D-146
    # this same chapter's densest 64-block chunk pushed the estimate over 50k.
    body = "".join(f"<p>{'lorem ipsum dolor sit amet ' * 80}</p>" for _ in range(120))
    doc_items = [("big", "text/big.xhtml", _xhtml(body))]
    report = assess_book(doc_items, landmarks_map={})
    assert report.required_output_tokens < 5_000


def test_required_output_tokens_ignores_skipped_chapters() -> None:
    # A huge index file is skipped, so it must not inflate the estimate.
    doc_items = [
        ("c1", "text/ch1.xhtml", _prose(paragraphs=3, chars_each=120)),
        ("idx", "back/index.xhtml", _big_prose(600_000)),
    ]
    report = assess_book(doc_items, landmarks_map={})
    assert report.required_output_tokens < 5_000  # driven by c1 only


# ── Phase 3: content signals (cast / non-prose / notes) ───────────────────


def test_recurring_named_entity_proxy() -> None:
    # Alice and London recur (≥5) → counted; 'Mr' is stoplisted even though it
    # recurs; "I'm" strips to the stem 'I' and is dropped; a one-off name is not
    # an established entity.
    recurring = "x told Mr Alice that I'm near London. " * 6   # Alice/London ×6
    body = f"<p>{recurring}y noticed Zephyr once.</p>"          # Zephyr ×1 → excluded
    doc_items = [("c1", "text/ch1.xhtml", _xhtml(body))]
    report = assess_book(doc_items, landmarks_map={})
    assert report.proper_noun_estimate == 2                     # Alice, London only
    assert {s.key for s in report.signals} == set()


def test_one_off_proper_nouns_not_counted() -> None:
    # Several names each mentioned once → none recur → estimate 0.
    body = "<p>x saw Alice. y saw Bob. z saw Carol in London.</p>"
    doc_items = [("c1", "text/ch1.xhtml", _xhtml(body))]
    report = assess_book(doc_items, landmarks_map={})
    assert report.proper_noun_estimate == 0


def test_table_heavy_book_flags_nonprose() -> None:
    rows = "".join(
        f"<tr><td>{'9' * 40}</td><td>{'8' * 40}</td></tr>" for _ in range(40)
    )
    body = f"<p>Intro paragraph.</p><table>{rows}</table>"
    doc_items = [("c1", "text/ch1.xhtml", _xhtml(body))]
    report = assess_book(doc_items, landmarks_map={})
    sig = _signal(report, "nonprose_heavy")
    assert sig is not None
    assert sig.severity == SEVERITY_YELLOW
    assert report.nonprose_ratio >= 0.15
    assert report.verdict == SEVERITY_YELLOW


def test_heavily_footnoted_book_flags_notes() -> None:
    refs = "".join(
        f'<a epub:type="noteref" href="notes.xhtml#n{i}">{i}</a>' for i in range(45)
    )
    body = f"<p>Body with many notes {refs}</p>"
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" '
        'xmlns:epub="http://www.idpf.org/2007/ops">\n'
        '<head><title>Stub</title></head>\n'
        f'<body>{body}</body>\n</html>\n'
    ).encode("utf-8")
    doc_items = [("c1", "text/ch1.xhtml", content)]
    report = assess_book(doc_items, landmarks_map={})
    assert report.note_ref_count >= 45
    assert _signal(report, "many_notes") is not None


# ── Phase 4: glossary coverage (Pass 1a sampling) ─────────────────────────


def test_glossary_coverage_full_for_short_book() -> None:
    # A small book (well under the 150k Pass-1a cap) → full coverage.
    doc_items = [("c1", "text/ch1.xhtml", _prose(paragraphs=5, chars_each=200))]
    report = assess_book(doc_items, landmarks_map={})
    assert report.glossary_coverage == 1.0


def test_glossary_coverage_drops_for_long_book() -> None:
    # ~450k prose chars → Pass 1a samples ~1/3 → coverage ≈ 0.33.
    big = _xhtml("".join(f"<p>{'x' * 900}</p>" for _ in range(500)))
    doc_items = [("c1", "text/ch1.xhtml", big)]
    report = assess_book(doc_items, landmarks_map={})
    assert 0.2 < report.glossary_coverage < 0.5


def test_clean_prose_has_no_content_signals() -> None:
    doc_items = [("c1", "text/ch1.xhtml", _prose(paragraphs=6))]
    report = assess_book(doc_items, landmarks_map={})
    assert _signal(report, "nonprose_heavy") is None
    assert _signal(report, "many_notes") is None
    assert report.nonprose_ratio < 0.15
    assert report.note_ref_count == 0


def test_non_translatable_large_chapter_not_flagged_large() -> None:
    """A 600 KB endnotes file is large but non-translatable — neither the
    large-chapter signal nor the assessment should flag it as a problem,
    and with a real chapter present it is not all-skipped either."""
    doc_items = [
        ("c1", "text/ch1.xhtml", _prose()),
        ("nts", "back/endnotes.xhtml", _big_prose(600_000)),
    ]
    report = assess_book(doc_items, landmarks_map={})
    assert _signal(report, "large_chapters") is None
    assert report.verdict == "green"
    assert report.n_translatable == 1


# ── assess_polishable_book (polish truncation pre-check) ──────────────────


def _write_chapters(tmp_path, files: dict[str, bytes]):
    """Write {filename: xhtml_bytes} into a chapters/ dir and return its path."""
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    for name, content in files.items():
        (chapters_dir / name).write_bytes(content)
    return chapters_dir


def test_assess_polishable_book_missing_dir_is_zero(tmp_path) -> None:
    # No chapters/ dir → fail-open 0, never raises.
    assert assess_polishable_book(tmp_path / "nope") == 0


def test_assess_polishable_book_empty_dir_is_zero(tmp_path) -> None:
    chapters_dir = tmp_path / "chapters"
    chapters_dir.mkdir()
    assert assess_polishable_book(chapters_dir) == 0


def test_assess_polishable_book_tiny_book_under_cap(tmp_path) -> None:
    # A couple of short chapters → a small figure well under any model's batch
    # output cap (32k for GPT-4.1, 64k otherwise).
    chapters_dir = _write_chapters(tmp_path, {
        "0001.xhtml": _prose(paragraphs=3, chars_each=120),
        "0002.xhtml": _prose(paragraphs=4, chars_each=120),
    })
    required = assess_polishable_book(chapters_dir)
    assert 0 < required < 24_000


def test_assess_polishable_book_single_large_block_large_figure(tmp_path) -> None:
    # A single oversized block produces a large output figure — the magnitude the
    # polish truncation ⚠ keys off (post-D-146, only a lone block can truncate;
    # many-block chapters split safely).
    body = f"<p>{'x' * 90_000}</p>"
    chapters_dir = _write_chapters(tmp_path, {"big.xhtml": _xhtml(body)})
    required = assess_polishable_book(chapters_dir)
    assert required > 24_000


def test_assess_polishable_book_uses_densest_chapter(tmp_path) -> None:
    # The max over chapters drives the figure: one tiny + one chapter with a
    # single oversized block must report the large block's need, not an average.
    dense = f"<p>{'x' * 90_000}</p>"
    chapters_dir = _write_chapters(tmp_path, {
        "0001.xhtml": _prose(paragraphs=2, chars_each=80),
        "0002.xhtml": _xhtml(dense),
    })
    assert assess_polishable_book(chapters_dir) > 24_000


def test_assess_polishable_book_many_blocks_not_flagged(tmp_path) -> None:
    # D-146 regression: a 96-block chapter of medium blocks is no longer a
    # truncation risk. Pre-D-146 the densest 64-block chunk (≈29k) cleared the
    # 24k cap and warned; now the metric is the largest single block (≈1.3k
    # chars → well under the cap), because the size-aware split bounds each
    # sub-batch.
    body = "".join(f"<p>{'x' * 1300}</p>" for _ in range(96))
    chapters_dir = _write_chapters(tmp_path, {"c.xhtml": _xhtml(body)})
    assert assess_polishable_book(chapters_dir) < 24_000


def test_assess_polishable_book_polish_expansion_below_translate(tmp_path) -> None:
    # Same content: polish (≈1.0 expansion) must estimate fewer output tokens
    # than translate (1.3), since polish rewrites at ~equal length.
    body = "".join(f"<p>{'lorem ipsum dolor sit amet ' * 40}</p>" for _ in range(20))
    chapters_dir = _write_chapters(tmp_path, {"c.xhtml": _xhtml(body)})
    polish_tokens = assess_polishable_book(chapters_dir)
    translate_tokens = assess_book(
        [("c", "c.xhtml", _xhtml(body))], landmarks_map={}
    ).required_output_tokens
    assert 0 < polish_tokens < translate_tokens


# ── polish_translatable_chars (polish cost-estimate scope, D-170) ──────────


def _write_source_epub(tmp_path, chapters: list[tuple[str, str, bytes]]):
    """Write a minimal source.epub with the given (uid, file_name, content)
    document items and return (source_path, {uid: roundtrip_get_content_bytes}).

    The returned bytes are read back through safe_read_epub — the exact form the
    translate pipeline writes through to chapters/ for a skipped chapter, so a
    test can reproduce a byte-identical passthrough immune to ebooklib's
    serialization.
    """
    book = new_book()
    book.set_identifier("scope-test")
    book.set_title("Scope Test")
    book.set_language("sv")
    items = []
    for uid, file_name, content in chapters:
        item = new_document(uid=uid, file_name=file_name, lang="sv")
        item.set_content(content)
        book.add_item(item)
        items.append(item)
    book.spine = items
    book.add_item(new_ncx())
    book.add_item(new_nav())
    source_path = tmp_path / "source.epub"
    write_book(book, source_path)

    roundtrip: dict[str, bytes] = {}
    rb = safe_read_epub(source_path)
    for it in documents(rb):
        roundtrip[it.get_id()] = it.get_content()
    return source_path, roundtrip


def test_polish_translatable_chars_excludes_passthrough(tmp_path) -> None:
    # Three chapters: two real translations + one apparatus chapter written
    # through byte-identical to source. The translatable total must count ONLY
    # the two translated files — the passthrough is what polish skips at runtime.
    src = [
        ("ch1", "ch1.xhtml", _xhtml("<p>source one</p>")),
        ("ch2", "ch2.xhtml", _xhtml("<p>source notes</p>", title="Notes")),
        ("ch3", "ch3.xhtml", _xhtml("<p>source three</p>")),
    ]
    source_path, roundtrip = _write_source_epub(tmp_path, src)

    tr1 = _xhtml("<p>översättning ett — längre text</p>")
    tr3 = _xhtml("<p>översättning tre</p>")
    chapters_dir = _write_chapters(tmp_path, {
        "ch1.xhtml": tr1,                 # real translation → counted
        "ch2.xhtml": roundtrip["ch2"],    # passthrough apparatus → excluded
        "ch3.xhtml": tr3,                 # real translation → counted
    })

    got = polish_translatable_chars(chapters_dir, source_path)
    assert got == len(tr1) + len(tr3)


def test_polish_translatable_chars_all_translated(tmp_path) -> None:
    # No passthrough → every file counts → equals the raw all-xhtml byte total
    # (the unscoped total_chapter_chars the estimate falls back to).
    source_path, _ = _write_source_epub(tmp_path, [
        ("ch1", "ch1.xhtml", _xhtml("<p>source one</p>")),
        ("ch2", "ch2.xhtml", _xhtml("<p>source two</p>")),
    ])
    a = _xhtml("<p>helt ny översättning ett</p>")
    b = _xhtml("<p>helt ny översättning två</p>")
    chapters_dir = _write_chapters(tmp_path, {"ch1.xhtml": a, "ch2.xhtml": b})
    assert polish_translatable_chars(chapters_dir, source_path) == len(a) + len(b)


def test_polish_translatable_chars_missing_source_counts_everything(tmp_path) -> None:
    # Fail-open: no source.epub → can't detect passthrough → count everything,
    # so the caller falls back to the unscoped total rather than under-counting.
    a = _xhtml("<p>one</p>")
    b = _xhtml("<p>two</p>")
    chapters_dir = _write_chapters(tmp_path, {"ch1.xhtml": a, "ch2.xhtml": b})
    got = polish_translatable_chars(chapters_dir, tmp_path / "nope.epub")
    assert got == len(a) + len(b)


def test_polish_translatable_chars_missing_dir_is_zero(tmp_path) -> None:
    assert polish_translatable_chars(tmp_path / "nope", tmp_path / "x.epub") == 0
