"""The term pass's request count is counted, not divided.

WHY THIS EXISTS

The term pass is the only glossary line whose cost scales with book length, so
it is the only one the frontend estimate has to model per book — and it was
modelling it as `ceil(chars / 130_000)`. Two structural errors, measured over
the 90-book library:

  * the `chars` it divided is `total_chapter_chars`, the sum of uncompressed
    XHTML byte sizes — prose AND markup. That runs 1.42x–2.28x the prose the
    pass actually slices, and the factor is a property of the publisher's
    markup, so no constant absorbs it;
  * `chunk_prose` packs WHOLE CHAPTERS, so a slice closes early whenever the
    next chapter will not fit. 18 of the 90 need more slices than the division
    gives even when handed the exact prose count.

Result: 35 of 90 books quoted exactly, 50 over, 5 under. On the run that
prompted this (*Bone Music*, EN→SV) the quote paid for 5 slices and the
provider billed 4 — 90 % of a $0.55-against-$0.38 gap.

So the assessment now reports the number the pass's own slicer produces. What
these tests hold is the JOIN: that the reported number is the same one the pass
will act on, and that nothing re-derives it on the side.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.epub import chapters_from_book, extract_book_chapters  # noqa: E402
from app.term_pass import _CHUNK_CHARS, _MAX_CHUNKS, term_pass_slices  # noqa: E402
from app.translatability import assess_epub  # noqa: E402

MAIN_TS = Path(__file__).resolve().parent.parent / "src" / "main.ts"


def _ch(title: str, chars: int) -> bytes:
    """A chapter of roughly `chars` characters of plain prose."""
    word = "lorem "
    body = (word * (chars // len(word) + 1))[:chars]
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f"<head><title>{title}</title></head>"
        f"<body><p>{body}</p></body>"
        "</html>"
    ).encode()


def _book(tmp_path: Path, chapter_chars: list[int]) -> Path:
    files = {f"html/ch{i}.xhtml": _ch(f"Chapter {i}", n)
             for i, n in enumerate(chapter_chars, start=1)}
    epub = build_epub_with_landmarks(
        [("bodymatter", name, f"Chapter {i}")
         for i, name in enumerate(files, start=1)],
        extra_files=files,
    )
    path = tmp_path / "book.epub"
    path.write_bytes(epub)
    return path


# ── The join: what is reported is what will run ─────────────────────────────

def test_the_assessment_reports_the_slicer_s_own_answer(tmp_path):
    """Two chapters that do not fit in one slice. The point is not the number —
    it is that the report and the pass agree on it, computed by one function."""
    path = _book(tmp_path, [90_000, 90_000])
    report = assess_epub(path)
    real = len(term_pass_slices(extract_book_chapters(str(path))))
    assert report.term_pass_slices == real
    assert report.to_dict()["term_pass_slices"] == real


def test_packing_is_what_the_division_could_not_see(tmp_path):
    """Two 90k chapters are 180k of prose — `ceil(180k/130k)` is 2, and 2 is
    also what the packer gives. Push it: three 70k chapters are 210k, which
    divides to 2, but whole-chapter packing needs 3 (70+70 fits, the third does
    not). This is the error no character total can predict, and the reason the
    fix is to COUNT rather than to divide better."""
    import math

    path = _book(tmp_path, [70_000, 70_000, 70_000])
    chapters = extract_book_chapters(str(path))
    prose = sum(len(c) for c in chapters)
    assert math.ceil(prose / _CHUNK_CHARS) == 2, "the fixture stopped being the case"
    assert len(term_pass_slices(chapters)) == 3
    assert assess_epub(path).term_pass_slices == 3


def test_the_cap_is_part_of_the_answer(tmp_path):
    """A monster book runs `_MAX_CHUNKS` calls, not fifty. An estimate that
    ignored the cap would quote a book that cannot be billed that way."""
    path = _book(tmp_path, [120_000] * (_MAX_CHUNKS + 4))
    assert assess_epub(path).term_pass_slices == _MAX_CHUNKS


def test_a_book_with_no_prose_reports_nothing_rather_than_zero():
    """`None` means "no exact figure" and sends the estimate back to its own
    arithmetic. A 0 would read as "this pass is free", which is the falsehood
    D-230 took out of the cost columns — and the reported value is written as
    `len(...) or None` precisely so the empty case cannot become a zero."""
    assert term_pass_slices([]) == []
    src = (Path(__file__).resolve().parent.parent
           / "app" / "translatability.py").read_text(encoding="utf-8")
    body = src.split("def assess_epub(", 1)[1].split("\ndef ", 1)[0]
    assert "or None" in body.split("term_pass_slices(", 1)[1].split("\n", 1)[0], \
        "an unsliceable book must report None, not 0"


def test_prepare_term_pass_slices_through_the_same_function(tmp_path):
    """One owner. If `prepare_term_pass` sliced on its own again, the estimate
    could be exactly right about a number the pass no longer uses."""
    from app.glossary import FastGlossary
    from app.term_pass import prepare_term_pass

    chapters = extract_book_chapters(str(_book(tmp_path, [70_000] * 3)))
    plan = prepare_term_pass(chapters, FastGlossary(), "Swedish")
    assert plan is not None
    assert len(plan.chunks) == len(term_pass_slices(chapters))

    src = (Path(__file__).resolve().parent.parent
           / "app" / "term_pass.py").read_text(encoding="utf-8")
    body = src.split("def prepare_term_pass(", 1)[1].split("\ndef ", 1)[0]
    assert "chunk_prose(" not in body, \
        "prepare_term_pass slices on its own again — one owner, or they drift"


def test_the_assessment_does_not_reopen_the_epub(tmp_path):
    """D-273 measured a second `safe_read_epub` of the same book at 541 MB →
    1 054 MB on a 501 MB illustrated one, which is why `assess_epub` opens once
    and passes the object around. The slice count must ride on that open book."""
    src = (Path(__file__).resolve().parent.parent
           / "app" / "translatability.py").read_text(encoding="utf-8")
    body = src.split("def assess_epub(", 1)[1].split("\ndef ", 1)[0]
    assert "chapters_from_book(book)" in body
    assert "extract_book_chapters" not in body, \
        "assess_epub re-opens the EPUB to count slices — reuse the open book"


def test_chapters_from_book_is_what_extract_book_chapters_returns(tmp_path):
    """The two must be the same text, or the count is of a different book than
    the one the pass reads."""
    from app.epub import safe_read_epub

    path = _book(tmp_path, [40_000, 40_000])
    assert chapters_from_book(safe_read_epub(path)) == \
        extract_book_chapters(str(path))


# ── The frontend contract ───────────────────────────────────────────────────

def test_the_estimate_prefers_the_reported_count():
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function termPassSliceCount(", 1)[1].split("\n}", 1)[0]
    assert "lastAssessReport?.term_pass_slices" in body
    assert "termPassChunks(estimateBookChars())" in body, \
        "the fallback must exist — the assessment has not landed on a fresh drop"


def test_the_term_line_is_not_scaled_by_the_chapter_selection():
    """The term pass reads the WHOLE book — `_terms_plan` and
    `build_glossary_fast` both hand it `extract_book_chapters(source)`. The
    shipped estimate scaled it by `selectedCharsFactor()` because it shared one
    `chars` with the translate line, so deselecting a chapter under-quoted it:
    D-251's shape on the one option priced per book."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function termPassSliceCount(", 1)[1].split("\n}", 1)[0]
    assert "selectedCharsFactor" not in body, \
        "the term pass does not get cheaper when chapters are deselected"


def test_the_estimate_still_has_a_fallback_path():
    """A sidecar too old to send the field, and the seconds before the
    assessment returns, both land here. Removing it would quote $0 for the
    largest glossary line."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function estimateJobCostUsd(", 1)[1].split("\n}\n", 1)[0]
    assert "termSlices ?? termPassChunks(chars)" in body
