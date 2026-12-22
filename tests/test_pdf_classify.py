"""The gate that decides whether a PDF may cost the user money.

Step 1 of docs/PDF_TRANSLATION_INVESTIGATION.md §13.3. Three of these tests pin
findings the 220-book corpus produced that the plan did not predict, and those
are the ones a later refactor is most likely to undo, because each looks like a
detail until it isn't:

  1. Text inside a Form XObject must be found (`all_texts=True` + recursion).
     Without it a page whose body is drawn through a form reads as empty and the
     book is called a scan. This is how 81 of the corpus's watermarked books
     first classified "correctly" for entirely the wrong reason.
  2. A watermark is text, and passes every character-shape and language test
     there is, because it is real writing. Only repetition separates it from a
     book. The E1 heuristics the external report recommended (printable share,
     character shape) measured IDENTICAL on watermark-only books and real
     books — 1.000 vs 1.000, 0.786 vs 0.785 — so nothing built on them can work.
  3. The verdict must be reached on content left AFTER boilerplate is removed.
     A watermarked scan at 350 raw chars/page and a real novel at 392 sit on
     opposite sides of that subtraction and the same side of the raw number.

The direction of failure is also pinned (`test_uncertain_input_is_refused`):
this gate fails CLOSED, unlike app/language_check.py, because a false accept
bills the user for translating a watermark while a false refusal costs an
apology.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_classify import (  # noqa: E402
    MIN_CONTENT_CHARS_PER_PAGE,
    MIN_TEXT_PAGE_SHARE,
    PdfVerdict,
    _content_profile,
    _normalise_line,
    _sample_indices,
    classify_pdf,
)
from fixtures.build_pdf import build_pdf, prose_pages  # noqa: E402

pdfminer = pytest.importorskip("pdfminer", reason="pdfminer.six drives the classifier")

WATERMARK = "Drakar och Demoner är © RiotMinds AB"


def write(tmp_path: Path, data: bytes, name: str = "book.pdf") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


# ── The three classes ───────────────────────────────────────────────────────

def test_prose_pdf_is_digital(tmp_path):
    """The happy path: real text on every page, all different."""
    verdict = classify_pdf(write(tmp_path, build_pdf(prose_pages(12))))
    assert verdict.kind == "digital"
    assert verdict.reason == "text_layer_ok"
    assert verdict.translatable


def test_image_only_pdf_is_scanned(tmp_path):
    """Pages that carry an image and no text at all."""
    pdf = build_pdf([[] for _ in range(12)], image_pages=set(range(12)))
    verdict = classify_pdf(write(tmp_path, pdf))
    assert verdict.kind == "scanned"
    assert verdict.reason == "no_text_layer"
    assert not verdict.translatable


def test_unmappable_glyphs_are_unreliable(tmp_path):
    """A font that will not say which characters it draws.

    Identity-H with no ToUnicode CMap: pdfminer emits `(cid:N)` because there is
    no answer to give. Rare — it fired on 2 of 178 corpus books — but when it
    fires the file is genuinely undecodable, and OCR is the wrong remedy to
    offer, so it must not be called "scanned".
    """
    pdf = build_pdf(prose_pages(12), broken_font=True)
    verdict = classify_pdf(write(tmp_path, pdf))
    assert verdict.kind == "unreliable"
    assert verdict.reason == "unmappable_glyphs"
    assert not verdict.translatable


# ── Finding 1: text inside a Form XObject ───────────────────────────────────

def test_text_inside_form_xobject_is_found(tmp_path):
    """The regression that made 81 corpus books right for the wrong reason.

    Identical prose, drawn through a Form XObject instead of the page's own
    content stream. A top-level-only walk — or default LAParams, which declines
    to lay out text inside figures — reads this as an empty page.
    """
    pdf = build_pdf(prose_pages(12), form_xobject=True)
    verdict = classify_pdf(write(tmp_path, pdf))
    assert verdict.kind == "digital", (
        f"body text drawn through a form read as {verdict.kind}: "
        f"{verdict.signals.get('chars_per_page')} chars/page"
    )
    assert verdict.signals["chars_per_page"] > MIN_CONTENT_CHARS_PER_PAGE


# ── Finding 2: the watermark is text, and only repetition catches it ────────

def test_watermark_over_images_is_scanned(tmp_path):
    """The corpus's dominant failure mode: pages of images under one stamp.

    46% of the corpus books look like this. There IS text, it IS well-formed
    language, and it is not the book.
    """
    pdf = build_pdf(
        [[WATERMARK] for _ in range(12)],
        image_pages=set(range(12)),
        form_xobject=True,
    )
    verdict = classify_pdf(write(tmp_path, pdf))
    assert verdict.kind == "scanned"
    assert verdict.reason == "watermark_only"
    assert verdict.signals["boilerplate_share"] > 0.9


def test_watermark_passes_the_character_tests_it_is_meant_to_fail(tmp_path):
    """Why the E1 heuristics cannot be the mechanism, stated as a test.

    The stamp is ordinary Swedish. Every character in it is printable, its word
    lengths are book-like, and a language detector names it confidently. If this
    test ever fails, the watermark stopped being well-formed text — and the
    verdict must STILL be `scanned`, which is what the assertion pins.
    """
    text = "\n".join([WATERMARK] * 12)
    assert all(c.isprintable() or c in "\n\r\t" for c in text)
    letters = [c for c in text if c.isalpha()]
    assert len(letters) / len(text.replace("\n", "")) > 0.7

    pdf = build_pdf([[WATERMARK] for _ in range(12)],
                    image_pages=set(range(12)), form_xobject=True)
    assert classify_pdf(write(tmp_path, pdf)).kind == "scanned"


def test_running_header_does_not_condemn_a_real_book(tmp_path):
    """The other direction: real books repeat things too.

    A running head and a folio on every page is normal typesetting. The corpus's
    highest boilerplate share among real books was 0.058, so the threshold has
    an order of magnitude of headroom — but only if the folio's digits are
    normalised away, or every page's number counts as its own unique line.
    """
    body = prose_pages(12)
    pages = [["THE PICTURE OF DORIAN GRAY", *lines, f"— {i + 1} —"]
             for i, lines in enumerate(body)]
    verdict = classify_pdf(write(tmp_path, build_pdf(pages)))
    assert verdict.kind == "digital"
    assert verdict.signals["boilerplate_share"] < 0.5


def test_folio_digits_are_normalised_into_one_recurring_line():
    """`Page 12` and `Page 13` are the same furniture, not two content lines."""
    assert _normalise_line("Page 12") == _normalise_line("Page 13")
    assert _normalise_line("  THE   TITLE  ") == "the title"

    # The body lines must differ in WORDS, not merely in a number — two lines
    # that differ only numerically are the same line to this function, by design.
    bodies = ["harbour lantern meridian", "quarry sextant thicket", "vellum windlass alcove",
              "bramble cistern dovetail", "escarpment furrow granary", "hawser inkwell jetty",
              "keystone lintel marshland", "nightjar orchard parapet",
              "quicklime rampart saltmarsh", "trellis undertow vestibule"]
    pages = [f"Chapter heading\npage {i}\n{body}" for i, body in enumerate(bodies)]
    profile = _content_profile(pages)
    assert "chapter heading" in profile.examples
    assert "page #" in profile.examples, "a numbered folio must collapse to one line"
    assert 0.0 < profile.boilerplate_share < 1.0


# ── Finding 3: the verdict is reached on content, not on raw volume ─────────

def test_thin_book_survives_and_thick_watermark_does_not(tmp_path):
    """The pair the raw character count cannot separate.

    Corpus measurement: a watermarked scan carried 350 raw chars/page and the
    thinnest real novel 392. Any threshold on the raw number gets one of them
    wrong; subtracting boilerplate first gets both right.
    """
    thin = classify_pdf(write(tmp_path, build_pdf(prose_pages(12)), "thin.pdf"))

    stamp = [WATERMARK, "Reproduction of this work is prohibited by law.",
             "All rights reserved by the publisher and its licensors."]
    heavy = classify_pdf(write(
        tmp_path,
        build_pdf([list(stamp) for _ in range(12)], image_pages=set(range(12))),
        "heavy.pdf",
    ))

    assert thin.kind == "digital"
    assert heavy.kind == "scanned"
    assert heavy.signals["chars_per_page"] > MIN_CONTENT_CHARS_PER_PAGE, (
        "fixture is not exercising the case: the stamp must be bulky enough that "
        "a raw-volume threshold would admit it"
    )
    assert heavy.signals["content_chars_per_page"] < MIN_CONTENT_CHARS_PER_PAGE


def test_one_dense_page_cannot_carry_nine_empty_ones(tmp_path):
    """The hybrid an average hides — and the corpus's only misclassification.

    A scanned book with a single text-bearing page measured
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 2881] characters across its ten sampled pages.
    That one page lifted it to 312 chars/page, comfortably over the volume
    threshold, and it classified as `digital` until the share of pages carrying
    text became part of the verdict. Translating it would have billed for a book
    that is 90% blank.
    """
    # The dense page must sit INSIDE the sampled range — a last page is front/end
    # matter as far as _sample_indices is concerned, and never read.
    dense = 6
    pages = [prose_pages(1, lines_per_page=30)[0] if i == dense else []
             for i in range(12)]
    verdict = classify_pdf(write(
        tmp_path, build_pdf(pages, image_pages=set(range(12)) - {dense})))
    assert verdict.signals["content_chars_per_page"] > MIN_CONTENT_CHARS_PER_PAGE, (
        "fixture is not exercising the case: the one dense page must lift the "
        "average over the volume threshold, or a simpler rule catches this"
    )
    assert verdict.kind == "scanned"
    assert verdict.reason == "mostly_image_pages"
    assert verdict.signals["text_page_share"] < MIN_TEXT_PAGE_SHARE


def test_an_illustrated_book_is_not_a_scan(tmp_path):
    """The other side of the same threshold.

    Full-page plates are normal in real books; the corpus's most heavily
    illustrated genuine book still carried text on 70% of its sampled pages.
    Three blank pages in ten must not condemn it.
    """
    body = prose_pages(12)
    pages = [[] if i in (2, 5, 9) else lines for i, lines in enumerate(body)]
    verdict = classify_pdf(write(tmp_path, build_pdf(pages, image_pages={2, 5, 9})))
    assert verdict.kind == "digital"
    assert verdict.signals["text_page_share"] >= MIN_TEXT_PAGE_SHARE


# ── Direction of failure, and the unreadable cases ──────────────────────────

def test_uncertain_input_is_refused(tmp_path):
    """Fail closed. Two pages of nothing is not a book, whatever the ratios say."""
    verdict = classify_pdf(write(tmp_path, build_pdf([[], []])))
    assert not verdict.translatable


def test_corrupt_file_is_a_verdict_not_an_exception(tmp_path):
    """Callers get one verdict object, never a verdict plus an exception table."""
    verdict = classify_pdf(write(tmp_path, b"%PDF-1.4\nthis is not a pdf\n"))
    assert verdict.kind == "unreadable"
    assert not verdict.translatable
    assert verdict.signals.get("error")


def test_missing_file_still_raises(tmp_path):
    """A path that does not exist is a bug in the caller, not a property of a book."""
    with pytest.raises(FileNotFoundError):
        classify_pdf(tmp_path / "nope.pdf")


def test_verdict_carries_the_numbers_it_decided_on(tmp_path):
    """A refusal the user disagrees with has to be answerable."""
    verdict = classify_pdf(write(tmp_path, build_pdf(prose_pages(12))))
    for key in ("pages", "chars_per_page", "boilerplate_share",
                "content_chars_per_page", "cid_ratio", "bad_char_ratio"):
        assert key in verdict.signals, f"{key} missing from signals"


# ── Sampling ────────────────────────────────────────────────────────────────

def test_sample_avoids_front_and_end_matter():
    """Front matter and the index are unlike the body in volume and repetition."""
    indices = _sample_indices(100)
    assert min(indices) >= 10
    assert max(indices) <= 90
    assert len(indices) == len(set(indices))


def test_sample_degrades_gracefully_on_short_documents():
    """A 1- to 3-page file must still yield pages, not an empty sample."""
    for pages in (1, 2, 3, 5):
        indices = _sample_indices(pages)
        assert indices, f"{pages}-page document produced no sample"
        assert max(indices) < pages
    assert _sample_indices(0) == []


def test_boilerplate_needs_enough_pages_to_mean_anything():
    """"Appears on most pages" is not a statement about a two-page document."""
    profile = _content_profile(["same line", "same line"])
    assert profile.boilerplate_share == 0.0
    assert profile.examples == []


def test_boilerplate_examples_are_returned_for_step_two():
    """Step 2 has to strip this furniture anyway — it is found here, so it is returned."""
    pages = [f"RUNNING HEAD\nbody text unique to page {i}" for i in range(10)]
    assert "running head" in _content_profile(pages).examples


def test_verdict_is_frozen():
    """A verdict is a record of a decision, not a mutable scratchpad."""
    verdict = PdfVerdict("digital", "text_layer_ok", "fine", {})
    with pytest.raises(Exception):
        verdict.kind = "scanned"  # type: ignore[misc]
