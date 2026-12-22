"""An RTL book translated into an LTR language must stop being right-to-left.

A user translated a Hebrew novel into English and got English prose that still
paged backwards and hugged the right margin. D-599 had already fixed the two
places direction was known to live — the spine's `page-progression-direction`
and the root `<html dir>` — and it was not enough, because direction also
lives:

  * on individual elements. The real Hebrew novel carries `dir="rtl"` on
    **2 236 `<p>` elements**; only the root `<html>` is rebuilt on write, so
    every one of them survived translation.
  * in the stylesheet. The real Arabic novel carries no `dir` and no spine
    direction at all — its RTL-ness is **~180 `direction: rtl` rules** in a
    stylesheet that `reinject_heads_in_output_epub` restores verbatim.

Either alone right-justifies the finished English text. See
docs/RTL_AND_POLISH_GATE_INVESTIGATION.md for the measurements, and
scripts/diag/rtl_e2e_all.py for the same matrix over the real books.

The narrowness is the load-bearing part: the flip runs ONLY when the source is
RTL and the target is not. `text-align: right` appears in 6 of 6 real
non-Latin books — including the Korean and Vietnamese ones, which are
left-to-right and mean something else entirely by it.
"""

from __future__ import annotations

from app.epub_backend import Book, new_book, new_document, new_resource, documents, stylesheets, images


from app.epub import apply_translation_metadata

_DC_NS = "http://purl.org/dc/elements/1.1/"


def _book(source_lang: str, *, doc: bytes, css: bytes) -> Book:
    """A minimal book that declares `source_lang` and carries one chapter and
    one stylesheet."""
    b = new_book()
    b.metadata.setdefault(_DC_NS, {})["language"] = [(source_lang, {})]
    c = new_document(uid="c1", file_name="c1.xhtml", title="One")
    c.set_content(doc)
    b.add_item(c)
    s = new_resource(uid="css", file_name="s.css",
                      media_type="text/css", content=css)
    b.add_item(s)
    return b


def _doc_of(b: Book) -> bytes:
    return next(iter(documents(b))).get_content()


def _css_of(b: Book) -> bytes:
    return next(iter(stylesheets(b))).get_content()


_HEBREW_DOC = (
    b'<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    b'<p dir="rtl">shalom</p><p dir=\'rtl\'>again</p><p>plain</p>'
    b"</body></html>"
)
_HEBREW_CSS = b"body { direction: rtl; text-align: right; writing-mode: rl-tb; }"


# ── the fix ────────────────────────────────────────────────────────────────
def test_hebrew_to_english_clears_every_direction_signal() -> None:
    b = _book("he", doc=_HEBREW_DOC, css=_HEBREW_CSS)
    apply_translation_metadata(b, "English")

    doc, css = _doc_of(b), _css_of(b)
    assert b'dir="rtl"' not in doc and b"dir='rtl'" not in doc
    assert b"<p>plain</p>" in doc, "an element without dir must be untouched"
    assert b"direction: ltr" in css
    assert b"text-align: start" in css
    assert b"writing-mode: lr-tb" in css


def test_arabic_stylesheet_only_book_is_flipped_too() -> None:
    """The Arabic novel's shape: nothing in the markup, everything in the CSS.
    The root-level fix alone leaves this book fully RTL."""
    b = _book("ar", doc=b"<html><body><p>x</p></body></html>",
              css=b"p { direction: rtl; }")
    apply_translation_metadata(b, "English")
    assert b"direction: ltr" in _css_of(b)


def test_a_regional_source_code_still_counts_as_rtl() -> None:
    b = _book("ar-EG", doc=_HEBREW_DOC, css=_HEBREW_CSS)
    apply_translation_metadata(b, "English")
    assert b'dir="rtl"' not in _doc_of(b)


# ── the narrowness ─────────────────────────────────────────────────────────
def test_an_ltr_source_is_never_touched() -> None:
    """Korean and Vietnamese books carry `text-align: right` for reasons that
    have nothing to do with bidi. Rewriting it would re-align their captions."""
    css = b"figcaption { text-align: right; }"
    b = _book("ko", doc=b"<html><body><p>x</p></body></html>", css=css)
    apply_translation_metadata(b, "English")
    assert _css_of(b) == css


def test_an_rtl_target_keeps_the_source_direction() -> None:
    """he -> ar is RTL to RTL. Flipping it would break a correct book."""
    b = _book("he", doc=_HEBREW_DOC, css=_HEBREW_CSS)
    apply_translation_metadata(b, "Arabic")
    assert b'dir="rtl"' in _doc_of(b)
    assert _css_of(b) == _HEBREW_CSS


def test_vertical_cjk_typesetting_is_never_flipped() -> None:
    """`writing-mode: vertical-rl` is vertical columns, not bidi — D-599. The
    bidi flip must not touch it even on a source it does treat as RTL; a
    horizontal target undoes it later, in `reinject_heads_in_output_epub`
    (tests/test_vertical_source_to_horizontal_target.py)."""
    css = b"body { direction: rtl; writing-mode: vertical-rl; }"
    b = _book("he", doc=b"<html><body/></html>", css=css)
    apply_translation_metadata(b, "English")
    out = _css_of(b)
    assert b"writing-mode: vertical-rl" in out, "vertical typesetting was flipped"
    assert b"direction: ltr" in out, "...but bidi direction still had to flip"


def test_the_literal_text_dir_rtl_in_prose_survives() -> None:
    """The document pass is a regex over bytes, anchored to a start tag. Prose
    that happens to discuss the attribute must not be edited."""
    doc = (b'<html><body><p>Set dir="rtl" on the root element.</p></body></html>')
    b = _book("he", doc=doc, css=b"")
    apply_translation_metadata(b, "English")
    assert b'Set dir="rtl" on the root' in _doc_of(b)


def test_physical_box_properties_are_left_alone() -> None:
    """`float: right` mirrors layout, not text direction. Guessing at it moves
    images in a book whose prose is by then already correct."""
    css = b"img { float: right; margin-left: 1em; }"
    b = _book("he", doc=b"<html><body/></html>", css=css)
    apply_translation_metadata(b, "English")
    assert _css_of(b) == css


def test_idempotent() -> None:
    b = _book("he", doc=_HEBREW_DOC, css=_HEBREW_CSS)
    apply_translation_metadata(b, "English")
    once_doc, once_css = _doc_of(b), _css_of(b)
    apply_translation_metadata(b, "English")
    assert (_doc_of(b), _css_of(b)) == (once_doc, once_css)
