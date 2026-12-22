"""Unit tests for app/editor_export.py + the `export-bilingual` sidecar path.

The export's whole value is that the two columns line up and that nothing goes
missing quietly, so those are what these tests hold down:

  - a paired chapter yields exactly one row per block, with stable ids
  - a row identical to the source is marked — but only when it has letters
  - an unpairable chapter is STILL rendered (stacked) and named in the notice
  - a chapter with only one side is likewise rendered and named
  - the file is self-contained and inert: no href, no src, no script, no
    attributes at all survive from the source EPUB
  - the head <title> never becomes a body row
  - a localised string whose placeholders were mangled by the translation sweep
    falls back to English instead of killing the export

The corpus-level gates (rows == independently recounted pairs, over all 74 books
in the reference library) live in the investigation, not here — a unit test
cannot prove them.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

import pytest

from app.editor_export import (
    ExportChapter,
    _safe_format,
    render_bilingual_html,
)

_NS = "http://www.w3.org/1999/xhtml"


def _xhtml(body: str, *, title: str = "Chapter title") -> str:
    return (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="{_NS}"><head><title>{title}</title></head>'
        f"<body>{body}</body></html>"
    )


def _render(chapters: list[ExportChapter], **kw) -> tuple[str, object]:
    return render_bilingual_html(
        title="A Book", author="An Author",
        left_label="Original · English", right_label="Translation · Swedish",
        chapters=chapters, generated_at=datetime(2026, 8, 15, 12, 0), **kw,
    )


# ── pairing ──────────────────────────────────────────────────────────────────

def test_paired_chapter_emits_one_row_per_block_with_stable_ids():
    ch = ExportChapter(
        chapter_id="ch01",
        label="One",
        left_html=_xhtml("<p>Alpha</p><p>Beta</p><p>Gamma</p>"),
        right_html=_xhtml("<p>Alfa</p><p>Beta-x</p><p>Gamma-x</p>"),
    )
    doc, stats = _render([ch])

    assert stats.chapters_paired == 1
    assert stats.rows == 3
    for i in range(3):
        assert f'id="ch01-{i}"' in doc
    assert "Alpha" in doc and "Alfa" in doc


def test_head_title_is_not_a_body_row():
    """_find_paragraphs matches <title> inside <head> on purpose — the chapter
    title is translated too — but it is not a row. bilingual.py filters it the
    same way; if this regressed, every chapter would gain a phantom first row."""
    ch = ExportChapter(
        chapter_id="ch01", label="One",
        left_html=_xhtml("<p>Only one block</p>", title="EN title"),
        right_html=_xhtml("<p>Bara ett block</p>", title="SV title"),
    )
    doc, stats = _render([ch])
    assert stats.rows == 1
    assert "EN title" not in doc


def test_block_present_on_one_side_only_still_pairs_when_counts_match():
    """An empty <p> opposite a translated one is a real row, not a spacer."""
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml("<p>Text</p><p></p>"),
        right_html=_xhtml("<p>Text</p><p>Extra</p>"),
    )
    _doc, stats = _render([ch])
    assert stats.rows == 2


def test_rows_empty_on_both_sides_are_dropped():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml("<p>Text</p><p>  </p>"),
        right_html=_xhtml("<p>Text</p><p></p>"),
    )
    _doc, stats = _render([ch])
    assert stats.rows == 1


# ── the identical-row marker ─────────────────────────────────────────────────

def test_identical_row_is_marked():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml("<p>Untranslated line</p><p>Hello</p>"),
        right_html=_xhtml("<p>Untranslated line</p><p>Hej</p>"),
    )
    doc, stats = _render([ch])
    assert stats.identical_rows == 1
    assert 'class="echo"' in doc


def test_letterless_identical_row_is_not_marked():
    """An ornament that matches itself is not an untranslated paragraph. Mirrors
    compareRowHasLetters in the viewer — without this gate every scene break and
    page number in the book would be flagged as untranslated."""
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml("<p>* * *</p><p>123</p>"),
        right_html=_xhtml("<p>* * *</p><p>123</p>"),
    )
    doc, stats = _render([ch])
    assert stats.identical_rows == 0
    assert 'class="echo"' not in doc


# ── nothing disappears quietly ───────────────────────────────────────────────

def test_unpairable_chapter_is_rendered_and_named():
    ch = ExportChapter(
        chapter_id="c", label="Mismatched chapter",
        left_html=_xhtml("<p>One</p><p>Two</p>"),
        right_html=_xhtml("<p>Ett</p><p>Tva</p><p>Tre</p>"),
    )
    doc, stats = _render([ch])

    assert stats.chapters_unpaired == 1
    assert stats.chapters_paired == 0
    assert len(stats.notices) == 1
    assert "Mismatched chapter" in stats.notices[0]
    # named in the file itself, not only in the return value
    assert "Mismatched chapter" in doc
    # and BOTH sides are still readable
    for word in ("One", "Two", "Ett", "Tva", "Tre"):
        assert word in doc


def test_one_sided_chapter_is_rendered_and_named():
    ch = ExportChapter(
        chapter_id="c", label="Never translated",
        left_html=_xhtml("<p>Source only</p>"), right_html=None,
    )
    doc, stats = _render([ch])

    assert stats.chapters_one_sided == 1
    assert "Never translated" in stats.notices[0]
    assert "Source only" in doc


def test_chapter_with_neither_side_is_counted_not_silently_gone():
    ch = ExportChapter(chapter_id="c", label="Ghost",
                       left_html=None, right_html=None)
    _doc, stats = _render([ch])
    assert stats.chapters_one_sided == 1
    assert "Ghost" in stats.notices[0]


# ── self-contained and inert ─────────────────────────────────────────────────

def test_anchor_keeps_text_and_loses_target():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml('<p>See <a href="notes.xhtml#n1">note 1</a>.</p>'),
        right_html=_xhtml('<p>Se <a href="notes.xhtml#n1">not 1</a>.</p>'),
    )
    doc, _stats = _render([ch])
    body = doc.split("<main>")[1]
    assert "note 1" in body and "not 1" in body
    assert "notes.xhtml" not in doc
    # No anchor element at all — not `<a href=…>` and not a bare `<a>` either.
    # A link in a standalone file points at a chapter that is not beside it, so
    # the element must not survive in any form.
    assert not re.search(r"<a[\s>]", body)


def test_image_becomes_a_visible_placeholder():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml('<p><img src="fig1.png" alt="Figure"/>Caption</p>'),
        right_html=_xhtml('<p><img src="fig1.png" alt="Figur"/>Bildtext</p>'),
    )
    doc, stats = _render([ch])
    assert "[image]" in doc
    assert "fig1.png" not in doc
    assert stats.rows == 1


def test_image_only_block_still_gets_a_row():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml('<p><img src="a.png"/></p>'),
        right_html=_xhtml('<p><img src="a.png"/></p>'),
    )
    _doc, stats = _render([ch])
    assert stats.rows == 1


def test_script_and_style_are_dropped_whole():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml('<p>Before<script>alert(1)</script>After</p>'),
        right_html=_xhtml("<p>Fore After</p>"),
    )
    doc, _stats = _render([ch])
    body = doc.split("<main>")[1]
    assert "alert(1)" not in body
    assert "<script" not in body
    assert "Before" in body and "After" in body


def test_no_source_attribute_survives():
    """Every element is re-emitted by name only. That is what makes the file
    inert — an `onclick` or a `style` from a publisher's EPUB cannot ride along."""
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml('<p class="x" onclick="boom()" style="color:red">'
                         '<em id="k">Hi</em></p>'),
        right_html=_xhtml("<p><em>Hej</em></p>"),
    )
    doc, _stats = _render([ch])
    body = doc.split("<main>")[1]
    assert "onclick" not in body
    assert "boom()" not in body
    assert 'id="k"' not in body
    assert "<em>Hi</em>" in body


def test_inline_emphasis_survives():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml("<p>A <em>word</em> and <strong>another</strong></p>"),
        right_html=_xhtml("<p>Ett <em>ord</em> och <strong>ett till</strong></p>"),
    )
    doc, _stats = _render([ch])
    assert "<em>ord</em>" in doc
    assert "<strong>ett till</strong>" in doc


def test_text_is_escaped():
    ch = ExportChapter(
        chapter_id="c", label="One",
        left_html=_xhtml("<p>5 &lt; 6 &amp; 7</p>"),
        right_html=_xhtml("<p>5 &lt; 6 &amp; 7</p>"),
    )
    doc, _stats = _render([ch])
    assert "5 &lt; 6 &amp; 7" in doc
    assert "5 < 6 & 7" not in doc


def test_document_is_standalone():
    doc, _stats = _render([ExportChapter("c", "One", _xhtml("<p>a</p>"),
                                         _xhtml("<p>b</p>"))])
    assert doc.startswith("<!DOCTYPE html>")
    assert "<style>" in doc          # CSS inlined, not linked
    assert 'rel="stylesheet"' not in doc
    assert "http://" not in doc.split("<main>")[0].replace(_NS, "")


# ── localisation robustness ──────────────────────────────────────────────────

def test_safe_format_falls_back_when_placeholders_are_mangled():
    out = _safe_format("{chapitre} har {left}", "{chapter} has {left}",
                       chapter="Ch 1", left=3)
    assert out == "Ch 1 has 3"


def test_safe_format_uses_the_translation_when_it_is_intact():
    out = _safe_format("{chapter} har {left}", "{chapter} has {left}",
                       chapter="Ch 1", left=3)
    assert out == "Ch 1 har 3"


def test_mangled_translation_does_not_sink_the_export():
    """The 42-language sweep is a machine pass. A run that renames a placeholder
    must degrade one sentence to English, not fail the user's export."""
    ch = ExportChapter(
        chapter_id="c", label="Mismatched",
        left_html=_xhtml("<p>a</p>"), right_html=_xhtml("<p>b</p><p>c</p>"),
    )
    doc, stats = _render([ch], strings={
        "notice.unpaired": "{kapitel} — {vanster} mot {hoger}",
    })
    assert stats.chapters_unpaired == 1
    assert "Mismatched" in stats.notices[0]   # English fallback, not a crash
    assert "Mismatched" in doc


def test_supplied_strings_are_used():
    ch = ExportChapter("c", "One", _xhtml("<p>a</p>"), _xhtml("<p>b</p>"))
    doc, _stats = _render([ch], strings={"foot.made": "Gjord {stamp}"})
    assert "Gjord 2026-08-15 12:00" in doc


def test_blank_supplied_string_falls_back_rather_than_emptying_the_chrome():
    ch = ExportChapter("c", "One", _xhtml("<p>a</p>"), _xhtml("<p>b</p>"))
    doc, _stats = _render([ch], strings={"foot.made": ""})
    assert "Exported from Libyx" in doc


# ── the sidecar wrapper ──────────────────────────────────────────────────────

def test_impl_rejects_an_unknown_pairing(tmp_path):
    from cli.sidecar import _export_bilingual_impl

    res = _export_bilingual_impl(
        "abc", str(tmp_path / "out.html"), "source_afterword", "L", "R")
    assert res["ok"] is False
    assert "pairing" in res["error"].lower()
    assert not (tmp_path / "out.html").exists()


def test_impl_reports_the_compare_error_rather_than_writing_a_file(
        tmp_path, monkeypatch):
    import cli.sidecar as sc

    monkeypatch.setattr(
        sc, "_compare_impl", lambda _id: {"ok": False, "error": "Unknown book"})
    out = tmp_path / "out.html"
    res = sc._export_bilingual_impl("abc", str(out), "source_translation", "L", "R")
    assert res["ok"] is False
    assert res["error"] == "Unknown book"
    assert not out.exists()


def test_impl_refuses_a_book_with_no_translation(tmp_path, monkeypatch):
    import cli.sidecar as sc

    monkeypatch.setattr(sc, "_compare_impl", lambda _id: {
        "ok": True, "translated": False, "chapters": []})
    out = tmp_path / "out.html"
    res = sc._export_bilingual_impl("abc", str(out), "source_translation", "L", "R")
    assert res["ok"] is False
    assert not out.exists()


def test_impl_writes_the_file_and_returns_its_counts(tmp_path, monkeypatch):
    import cli.sidecar as sc

    monkeypatch.setattr(sc, "_compare_impl", lambda _id: {
        "ok": True, "translated": True, "title": "T", "author": "A",
        "chapters": [{
            "chapter_id": "ch1", "name": "One", "source_blocks": 2,
            "source_html": _xhtml("<p>One</p><p>Same</p>"),
            "translated_html": _xhtml("<p>Ett</p><p>Same</p>"),
            "polished_html": None,
        }],
    })
    out = tmp_path / "out.html"
    res = sc._export_bilingual_impl(
        "abc", str(out), "source_translation", "Original", "Translation")

    assert res["ok"] is True
    assert res["rows"] == 2
    assert res["identical_rows"] == 1
    assert res["chapters_paired"] == 1
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert res["bytes"] == len(text.encode("utf-8"))
    assert "Ett" in text


def test_impl_drops_covers_and_nav_documents(tmp_path, monkeypatch):
    """source_blocks == 0 is a cover or a nav document: nothing to review on
    either side. Unlike a never-translated chapter, omitting it hides nothing."""
    import cli.sidecar as sc

    monkeypatch.setattr(sc, "_compare_impl", lambda _id: {
        "ok": True, "translated": True, "title": "T", "author": "",
        "chapters": [
            {"chapter_id": "cover", "name": "Cover", "source_blocks": 0,
             "source_html": _xhtml('<p><img src="c.jpg"/></p>'),
             "translated_html": None, "polished_html": None},
            {"chapter_id": "ch1", "name": "One", "source_blocks": 1,
             "source_html": _xhtml("<p>Text</p>"),
             "translated_html": _xhtml("<p>Text-sv</p>"), "polished_html": None},
        ],
    })
    out = tmp_path / "out.html"
    res = sc._export_bilingual_impl("abc", str(out), "source_translation", "L", "R")
    assert res["chapters_paired"] == 1
    assert res["chapters_one_sided"] == 0
    assert "Cover" not in out.read_text(encoding="utf-8")


def test_impl_pairing_selects_the_polished_side(tmp_path, monkeypatch):
    import cli.sidecar as sc

    monkeypatch.setattr(sc, "_compare_impl", lambda _id: {
        "ok": True, "translated": True, "title": "T", "author": "",
        "chapters": [{
            "chapter_id": "ch1", "name": "One", "source_blocks": 1,
            "source_html": _xhtml("<p>SOURCE</p>"),
            "translated_html": _xhtml("<p>DRAFT</p>"),
            "polished_html": _xhtml("<p>POLISHED</p>"),
        }],
    })
    out = tmp_path / "out.html"
    sc._export_bilingual_impl("abc", str(out), "source_polished", "L", "R")
    text = out.read_text(encoding="utf-8")
    assert "POLISHED" in text and "SOURCE" in text
    assert "DRAFT" not in text


@pytest.mark.parametrize("pairing", [
    "source_translation", "source_polished", "translation_polished",
])
def test_every_viewer_pairing_is_exportable(pairing, tmp_path, monkeypatch):
    """The three names must stay in step with ComparePairing in main.ts — a
    pairing the viewer offers but the export rejects is a dead button."""
    import cli.sidecar as sc

    monkeypatch.setattr(sc, "_compare_impl", lambda _id: {
        "ok": True, "translated": True, "title": "T", "author": "",
        "chapters": [{
            "chapter_id": "ch1", "name": "One", "source_blocks": 1,
            "source_html": _xhtml("<p>a</p>"),
            "translated_html": _xhtml("<p>b</p>"),
            "polished_html": _xhtml("<p>c</p>"),
        }],
    })
    res = sc._export_bilingual_impl(
        "abc", str(tmp_path / f"{pairing}.html"), pairing, "L", "R")
    assert res["ok"] is True
    assert res["rows"] == 1


def test_labels_file_round_trips_through_the_cli_wrapper(tmp_path, monkeypatch):
    """_run_export_bilingual reads the localised chrome from a temp file (argv
    has a length limit and these are 42-language strings)."""
    import cli.sidecar as sc

    seen: dict = {}

    def _fake(epub_id, out_path, pairing, left_label, right_label, strings=None):
        seen.update(left=left_label, right=right_label, strings=strings)
        return {"ok": True}

    monkeypatch.setattr(sc, "_export_bilingual_impl", _fake)
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({
        "left": "Original · Engelska", "right": "Oversattning · Svenska",
        "strings": {"foot.made": "Gjord {stamp}"},
    }), encoding="utf-8")

    rc = sc._run_export_bilingual(
        "abc", str(tmp_path / "o.html"), "source_translation", str(labels))
    assert rc == 0
    assert seen["left"] == "Original · Engelska"
    assert seen["strings"] == {"foot.made": "Gjord {stamp}"}


def test_cli_wrapper_survives_a_missing_labels_file(tmp_path, monkeypatch):
    import cli.sidecar as sc

    rc = sc._run_export_bilingual(
        "abc", str(tmp_path / "o.html"), "source_translation",
        str(tmp_path / "nope.json"))
    assert rc == 0          # structured failure, never a crashed sidecar
