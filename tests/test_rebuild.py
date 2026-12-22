"""Unit tests for app/rebuild.py — rebuilding a book's EPUB from disk, and the
human-edit overlay that rides on top of it.

What these hold down:

  - the overlay is an OVERLAY: the machine's chapter files are never written
  - an edit is applied by block index in the pipeline's own partition
  - an edit whose paragraph has since been rewritten is STALE and is reported,
    never applied on top of the new text
  - an edit that is not well-formed leaves the paragraph alone
  - reverting every block deletes the file rather than leaving an empty husk
  - the TOC harvest refuses a tree of a different shape instead of guessing
  - a cached TOC is applied without any LLM call

The corpus gate — rebuilding all 33 delivered books and comparing them against
the EPUBs the original runs produced — is in the investigation, not here.
"""

from __future__ import annotations

import json

import pytest

from app.rebuild import (
    PASS_POLISH,
    PASS_TRANSLATE,
    BlockEdit,
    ChapterEdits,
    EditReport,
    apply_edits_to_chapter,
    count_edits,
    load_chapter_edits,
    save_chapter_edits,
)
from app.storage import BookPaths

_NS = "http://www.w3.org/1999/xhtml"


def _xhtml(body: str) -> bytes:
    return (
        f'<?xml version="1.0" encoding="utf-8"?>'
        f'<html xmlns="{_NS}"><head><title>T</title></head>'
        f"<body>{body}</body></html>"
    ).encode("utf-8")


def _paths(tmp_path) -> BookPaths:
    root = tmp_path / "book"
    root.mkdir(parents=True, exist_ok=True)
    return BookPaths(epub_id="abc123def456", root=root)


def _text(xhtml: bytes) -> str:
    """Body text, one space per block boundary. `itertext()` alone would run
    adjacent paragraphs together ("OneTwo") and hide exactly the kind of
    misplacement these tests exist to catch."""
    from lxml import etree
    root = etree.fromstring(xhtml, etree.XMLParser(recover=True))
    body = root.xpath("//*[local-name()='body']")[0]
    parts = [" ".join("".join(el.itertext()).split()) for el in body]
    return " ".join(p for p in parts if p)


class _Link:
    """Stands in for an ebooklib TOC Link — only `.title` is read."""
    def __init__(self, title: str) -> None:
        self.title = title


class _Book:
    """Stands in for an EpubBook — only `.toc` is read."""
    def __init__(self, toc) -> None:
        self.toc = toc


# ── applying an edit ─────────────────────────────────────────────────────────

def test_edit_replaces_the_addressed_block_only():
    xhtml = _xhtml("<p>One</p><p>Two</p><p>Three</p>")
    edits = ChapterEdits("ch1", {1: BlockEdit(1, "Two, rewritten", "Two")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 1
    assert report.stale == 0
    assert _text(out) == "One Two, rewritten Three"


def test_edit_keeps_inline_markup():
    xhtml = _xhtml("<p>plain</p>")
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "a <em>word</em> here", "plain")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 1
    assert b"<em" in out
    assert _text(out) == "a word here"


def test_stale_edit_is_reported_and_not_applied():
    """The paragraph was rewritten (a polish pass ran) after the edit was made.
    Applying it would silently undo work the user paid for, on text they never
    looked at again."""
    xhtml = _xhtml("<p>The model rewrote this</p>")
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "my version", was="The old text")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 0
    assert report.stale == 1
    assert "changed after the edit" in report.stale_detail[0]
    assert _text(out) == "The model rewrote this"


def test_editing_an_untranslated_block_clears_its_failure_markers():
    """A paragraph the models gave up on and the user then translated by hand is
    translated. Leaving the stamp on would count it as a failure forever."""
    xhtml = _xhtml(
        '<p data-epyx-untranslated="true" data-epyx-block-id="3">'
        'Left in English<!-- EPYX-UNTRANSLATED-3 --></p>')
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "Kvar p&#229; engelska",
                                              was="Left in English")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 1
    assert b"data-epyx-untranslated" not in out
    assert b"data-epyx-block-id" not in out
    assert b"EPYX-UNTRANSLATED-3" not in out


def test_an_untouched_untranslated_block_keeps_its_markers():
    """The counterpart, and the reason the clear has to sit on the applied path:
    an edit elsewhere in the chapter must not launder a block nobody fixed."""
    xhtml = _xhtml(
        "<p>Ordinary</p>"
        '<p data-epyx-untranslated="true" data-epyx-block-id="3">Left in English</p>')
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "Vanlig", was="Ordinary")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 1
    assert b"data-epyx-untranslated" in out


def test_edit_past_the_end_is_stale_not_misapplied():
    """A chapter that lost paragraphs must not have the edit land on whichever
    one now sits at that index."""
    xhtml = _xhtml("<p>Only one</p>")
    edits = ChapterEdits("ch1", {7: BlockEdit(7, "x", "y")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 0
    assert report.stale == 1
    assert "no longer exists" in report.stale_detail[0]
    assert _text(out) == "Only one"


def test_malformed_edit_leaves_the_paragraph_untouched():
    xhtml = _xhtml("<p>Good text</p>")
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "<em>unclosed", "Good text")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 0
    assert report.unparsable == 1
    assert _text(out) == "Good text"


def test_an_edit_with_no_fingerprint_is_applied():
    """`was` empty means "no fingerprint recorded" — an overlay written by an
    older build. It still applies; the guard is an improvement, not a gate that
    silently drops older edits."""
    xhtml = _xhtml("<p>Anything</p>")
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "new", was="")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)
    assert report.applied == 1
    assert _text(out) == "new"


def test_head_title_is_not_addressable_as_a_block():
    """_find_paragraphs matches <title> in <head>; the overlay must index the
    same body-only partition the export numbers its rows with, or every edit
    would land one paragraph off."""
    xhtml = _xhtml("<p>First</p><p>Second</p>")
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "CHANGED", "First")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)

    assert report.applied == 1
    assert _text(out) == "CHANGED Second"


def test_unchanged_chapter_is_returned_byte_identical():
    """Nothing applied must mean nothing re-serialised — a rebuild that
    round-trips every chapter through lxml would rewrite markup it was never
    asked to touch."""
    xhtml = _xhtml("<p>One</p>")
    edits = ChapterEdits("ch1", {0: BlockEdit(0, "x", was="something else")})
    report = EditReport()

    out = apply_edits_to_chapter(xhtml, edits, chapter_label="ch1", report=report)
    assert out is xhtml


# ── the overlay on disk ──────────────────────────────────────────────────────

def test_save_then_load_round_trips(tmp_path):
    paths = _paths(tmp_path)
    save_chapter_edits(paths, PASS_TRANSLATE, "ch1", "ch1", {
        3: BlockEdit(3, "<em>new</em>", "old", edited_at=1.0),
    })

    loaded = load_chapter_edits(paths, PASS_TRANSLATE, "ch1")
    assert loaded is not None
    assert loaded.blocks[3].html == "<em>new</em>"
    assert loaded.blocks[3].was == "old"


def test_saving_an_empty_map_deletes_the_file(tmp_path):
    """"the user reverted everything" and "there is an overlay here" must not
    look the same to the rebuild or to the edited-chapter markers."""
    paths = _paths(tmp_path)
    save_chapter_edits(paths, PASS_TRANSLATE, "ch1", "ch1",
                       {0: BlockEdit(0, "x", "y")})
    assert (paths.edits(PASS_TRANSLATE) / "ch1.json").exists()

    save_chapter_edits(paths, PASS_TRANSLATE, "ch1", "ch1", {})
    assert not (paths.edits(PASS_TRANSLATE) / "ch1.json").exists()
    assert load_chapter_edits(paths, PASS_TRANSLATE, "ch1") is None


def test_the_two_passes_have_separate_overlays(tmp_path):
    """46% of the reference library has both a translation and a polish, and it
    is the polished text that ships — an edit to one is not an edit to the other."""
    paths = _paths(tmp_path)
    save_chapter_edits(paths, PASS_TRANSLATE, "ch1", "ch1",
                       {0: BlockEdit(0, "draft edit", "x")})
    save_chapter_edits(paths, PASS_POLISH, "ch1", "ch1",
                       {0: BlockEdit(0, "polished edit", "x")})

    assert load_chapter_edits(paths, PASS_TRANSLATE, "ch1").blocks[0].html == "draft edit"
    assert load_chapter_edits(paths, PASS_POLISH, "ch1").blocks[0].html == "polished edit"


def test_a_corrupt_overlay_is_ignored_not_fatal(tmp_path):
    paths = _paths(tmp_path)
    p = paths.edits(PASS_TRANSLATE) / "ch1.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{ not json", encoding="utf-8")

    assert load_chapter_edits(paths, PASS_TRANSLATE, "ch1") is None


def test_an_unknown_schema_is_ignored(tmp_path):
    paths = _paths(tmp_path)
    p = paths.edits(PASS_TRANSLATE) / "ch1.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"schema": 99, "blocks": {"0": {"html": "x"}}}),
                 encoding="utf-8")

    assert load_chapter_edits(paths, PASS_TRANSLATE, "ch1") is None


def test_count_edits_spans_the_book(tmp_path):
    paths = _paths(tmp_path)
    save_chapter_edits(paths, PASS_POLISH, "ch1", "ch1",
                       {0: BlockEdit(0, "a", "x"), 5: BlockEdit(5, "b", "y")})
    save_chapter_edits(paths, PASS_POLISH, "ch2", "ch2", {2: BlockEdit(2, "c", "z")})

    assert count_edits(paths, PASS_POLISH) == (3, 2)
    assert count_edits(paths, PASS_TRANSLATE) == (0, 0)


def test_count_edits_on_a_book_with_none(tmp_path):
    assert count_edits(_paths(tmp_path), PASS_TRANSLATE) == (0, 0)


# ── the table of contents ────────────────────────────────────────────────────

def test_cached_toc_is_applied_without_an_llm(tmp_path, monkeypatch):
    """The one step of the original build that can spend money. A rebuild that
    quietly billed for a table of contents the user already paid for would be
    the worst kind of surprise — behind a button that looks free."""
    import app.rebuild as rb
    from app.translator import _post_blocks_to_llm  # noqa: F401 — imported to patch its home

    paths = _paths(tmp_path)
    paths.toc_titles.write_text(json.dumps({
        "target_language": "Swedish",
        "titles": {"Chapter One": "Kapitel ett"},
    }), encoding="utf-8")

    links = [_Link("Chapter One"), _Link("Chapter Two")]
    import app.translator as tr
    monkeypatch.setattr(tr, "_collect_toc_items", lambda _toc: links)
    monkeypatch.setattr(tr, "_fix_toc_titles_from_nav", lambda _b: None)

    def _boom(*_a, **_k):  # pragma: no cover — must never be reached
        raise AssertionError("the rebuild called the LLM for the TOC")
    monkeypatch.setattr(tr, "_post_blocks_to_llm", _boom)

    applied, total = rb._apply_cached_toc(_Book(links), paths, "Swedish")

    assert (applied, total) == (1, 2)
    assert links[0].title == "Kapitel ett"
    assert links[1].title == "Chapter Two"   # no cache entry → left alone


def test_toc_cache_for_another_language_is_not_used(tmp_path, monkeypatch):
    import app.rebuild as rb
    import app.translator as tr

    paths = _paths(tmp_path)
    paths.toc_titles.write_text(json.dumps({
        "target_language": "German", "titles": {"Chapter One": "Kapitel eins"},
    }), encoding="utf-8")

    links = [_Link("Chapter One")]
    monkeypatch.setattr(tr, "_collect_toc_items", lambda _toc: links)
    monkeypatch.setattr(tr, "_fix_toc_titles_from_nav", lambda _b: None)

    applied, _total = rb._apply_cached_toc(_Book(links), paths, "Swedish")

    assert applied == 0
    assert links[0].title == "Chapter One"


def test_toc_harvest_refuses_a_tree_of_a_different_shape(tmp_path, monkeypatch):
    """Matching by position is only sound when the two trees came from the same
    source. A different shape is refused rather than mapped by guesswork."""
    import app.rebuild as rb
    import app.translator as tr

    paths = _paths(tmp_path)
    paths.source.write_bytes(b"x")
    delivered = tmp_path / "out.epub"
    delivered.write_bytes(b"y")

    monkeypatch.setattr(rb, "safe_read_epub", lambda _p: _Book([]))
    seq = [[_Link("A"), _Link("B")], [_Link("Ä")]]
    monkeypatch.setattr(tr, "_collect_toc_items", lambda _t: seq.pop(0))

    assert rb.harvest_toc_titles(paths, delivered, "Swedish") == 0
    assert not paths.toc_titles.exists()


def test_toc_harvest_writes_what_it_learned(tmp_path, monkeypatch):
    import app.rebuild as rb
    import app.translator as tr

    paths = _paths(tmp_path)
    paths.source.write_bytes(b"x")
    delivered = tmp_path / "out.epub"
    delivered.write_bytes(b"y")

    monkeypatch.setattr(rb, "safe_read_epub", lambda _p: _Book([]))
    seq = [[_Link("Chapter One")], [_Link("Kapitel ett")]]
    monkeypatch.setattr(tr, "_collect_toc_items", lambda _t: seq.pop(0))

    assert rb.harvest_toc_titles(paths, delivered, "Swedish") == 1
    data = json.loads(paths.toc_titles.read_text(encoding="utf-8"))
    assert data["target_language"] == "Swedish"
    assert data["titles"]["Chapter One"] == "Kapitel ett"


def test_toc_harvest_never_overwrites_a_paid_cache_entry(tmp_path, monkeypatch):
    """What is already cached was PAID for against this language; a harvest is
    inference from a file on disk. The cache wins where the two overlap."""
    import app.rebuild as rb
    import app.translator as tr

    paths = _paths(tmp_path)
    paths.source.write_bytes(b"x")
    paths.toc_titles.write_text(json.dumps({
        "target_language": "Swedish", "titles": {"Chapter One": "PAID"},
    }), encoding="utf-8")
    delivered = tmp_path / "out.epub"
    delivered.write_bytes(b"y")

    monkeypatch.setattr(rb, "safe_read_epub", lambda _p: _Book([]))
    seq = [[_Link("Chapter One"), _Link("Chapter Two")],
           [_Link("HARVESTED"), _Link("Kapitel tva")]]
    monkeypatch.setattr(tr, "_collect_toc_items", lambda _t: seq.pop(0))

    rb.harvest_toc_titles(paths, delivered, "Swedish")
    titles = json.loads(paths.toc_titles.read_text(encoding="utf-8"))["titles"]
    assert titles["Chapter One"] == "PAID"
    assert titles["Chapter Two"] == "Kapitel tva"


def test_toc_harvest_discards_a_cache_left_from_another_language(tmp_path, monkeypatch):
    """Translating the same book into a second language must not inherit the
    first language's titles. The existing cache is only honoured when it was
    written for the language being harvested — otherwise it is stale by
    definition and the harvest replaces it outright."""
    import app.rebuild as rb
    import app.translator as tr

    paths = _paths(tmp_path)
    paths.source.write_bytes(b"x")
    paths.toc_titles.write_text(json.dumps({
        "target_language": "German", "titles": {"Chapter One": "Kapitel eins"},
    }), encoding="utf-8")
    delivered = tmp_path / "out.epub"
    delivered.write_bytes(b"y")

    monkeypatch.setattr(rb, "safe_read_epub", lambda _p: _Book([]))
    seq = [[_Link("Chapter One")], [_Link("Kapitel ett")]]
    monkeypatch.setattr(tr, "_collect_toc_items", lambda _t: seq.pop(0))

    rb.harvest_toc_titles(paths, delivered, "Swedish")

    data = json.loads(paths.toc_titles.read_text(encoding="utf-8"))
    assert data["target_language"] == "Swedish"
    assert data["titles"]["Chapter One"] == "Kapitel ett"   # not "Kapitel eins"


def test_toc_harvest_on_a_missing_file_is_a_no_op(tmp_path):
    paths = _paths(tmp_path)
    assert harvest_missing(paths) == 0


def harvest_missing(paths) -> int:
    from app.rebuild import harvest_toc_titles
    return harvest_toc_titles(paths, paths.root / "nope.epub", "Swedish")


# ── the rebuild's own guards ─────────────────────────────────────────────────

def test_rebuild_rejects_an_unknown_pass(tmp_path):
    from app.rebuild import rebuild_output_epub

    with pytest.raises(ValueError, match="pass_kind"):
        rebuild_output_epub(
            _paths(tmp_path), pass_kind="afterword",
            output_path=tmp_path / "o.epub", target_language="Swedish")


# ── crediting the person ─────────────────────────────────────────────────────

def test_human_edits_land_where_the_colophon_reads_them():
    """_render_summary_section's canonical dict is `translate_stats or
    polish_stats` — the translation's record wins even on a polished book.
    Stamping the other one puts the row where nothing reads it."""
    from app.colophon import build_colophon_xhtml
    from app.rebuild import _stamp_human_edits

    t_stats = {"kind": "translate", "total_chapters": 5, "translatable_chapters": 5}
    p_stats = {"kind": "polish", "total_chapters": 5, "translatable_chapters": 5}

    t_out, p_out = _stamp_human_edits(t_stats, p_stats, applied=7, chapters=2)

    assert t_out["human_edits"] == 7
    assert "human_edits" not in p_out
    doc = build_colophon_xhtml(
        meta={"title": "T", "author": "A"}, epub_id="abc123",
        target_language="Swedish", translate_stats=t_out, polish_stats=p_out)
    from app.colophon import _L10N
    assert _L10N["Swedish"]["human_edits"] in doc      # D-633: no longer English


def test_human_edits_fall_back_to_polish_stats_when_there_is_no_translate_record():
    from app.rebuild import _stamp_human_edits

    p_stats = {"kind": "polish"}
    t_out, p_out = _stamp_human_edits(None, p_stats, applied=3, chapters=1)
    assert t_out is None
    assert p_out["human_edits"] == 3


def test_stamping_never_mutates_the_summary_on_disk():
    """The summary JSON records what the RUN did — a different question, which
    must stay answerable after any number of rebuilds."""
    from app.rebuild import _stamp_human_edits

    t_stats = {"kind": "translate"}
    t_out, _p = _stamp_human_edits(t_stats, None, applied=4, chapters=1)
    assert t_out is not t_stats
    assert "human_edits" not in t_stats


def test_nothing_applied_stamps_nothing():
    from app.rebuild import _stamp_human_edits

    t_stats = {"kind": "translate"}
    t_out, p_out = _stamp_human_edits(t_stats, None, applied=0, chapters=0)
    assert t_out is t_stats and p_out is None


# ── normalising what a contenteditable produced ──────────────────────────────

def test_unclosed_br_becomes_xhtml():
    from app.rebuild import normalise_edit_html
    assert normalise_edit_html("one<br>two") == "one<br/>two"


def test_presentational_attributes_are_dropped_but_the_books_own_are_kept():
    """`style` goes, `class`/`id` stay.

    This assertion was the other way round until the whitelist measured its own
    cost: dropping attributes wholesale is easy to reason about, but the markup
    being normalised is overwhelmingly the BOOK's, not something pasted, so it
    deleted the publisher's styling from every paragraph anyone corrected.
    """
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html('<span class="x" style="color:red" id="k">hi</span>')
    assert 'class="x"' in out and 'id="k"' in out
    assert "style" not in out and "color:red" not in out


def test_footnote_anchor_survives_an_edit():
    """The bug this whitelist exists for: 17.55% of the library's blocks carry an
    `<a>`, and fixing a comma in one of them used to delete the footnote."""
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html(
        'Hon gick hem.<sup><a href="notes.xhtml#n7" epub:type="noteref" '
        'id="ref7">7</a></sup>')
    assert 'href="notes.xhtml#n7"' in out
    assert 'epub:type="noteref"' in out
    assert 'id="ref7"' in out


def test_an_inline_image_survives_an_edit():
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html('a <img src="../images/plate.jpg" alt="Plate"/> b')
    assert 'src="../images/plate.jpg"' in out
    assert 'alt="Plate"' in out


@pytest.mark.parametrize("href", [
    "javascript:alert(1)",
    "java\nscript:alert(1)",       # browsers ignore control chars inside a scheme
    "JavaScript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "vbscript:msgbox(1)",
])
def test_unsafe_hrefs_are_dropped_while_the_text_stays(href):
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html(f'click <a href="{href}">here</a>')
    assert "href" not in out
    assert "alert" not in out and "msgbox" not in out
    assert "here" in out


@pytest.mark.parametrize("href", [
    "#note7", "notes.xhtml#n7", "../text/ch2.xhtml",
    "https://example.org/x", "mailto:a@b.example",
])
def test_ordinary_hrefs_are_kept(href):
    from app.rebuild import normalise_edit_html
    assert f'href="{href}"' in normalise_edit_html(f'<a href="{href}">x</a>')


def test_an_untranslated_marker_comment_never_becomes_visible_text():
    """Measured over the library: 273 blocks carried a `<!-- EPYX-UNTRANSLATED-n -->`
    comment, and normalisation promoted its body into the paragraph's prose — so
    correcting such a paragraph by hand printed the marker into the book."""
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html("1.<!-- EPYX-UNTRANSLATED-1 -->")
    assert "EPYX-UNTRANSLATED" not in out
    assert out.strip() == "1."


def test_pasted_script_is_dropped_whole():
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html("before<script>alert(1)</script>after")
    assert "alert(1)" not in out
    assert "before" in out and "after" in out


def test_block_markup_is_flattened_to_its_text():
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html("<div><p>one</p></div>")
    assert out == "one"


def test_inline_emphasis_survives_normalisation():
    from app.rebuild import normalise_edit_html
    assert normalise_edit_html("a <em>b</em> c") == "a <em>b</em> c"


def test_bare_ampersand_is_escaped():
    from app.rebuild import normalise_edit_html
    out = normalise_edit_html("Marks & Spencer")
    assert out == "Marks &amp; Spencer"


def test_normalised_output_always_parses_as_xml():
    """The whole point: whatever the browser handed over must be loadable by
    _set_inner_html later, or the edit is rejected long after the user stopped
    looking at it."""
    from lxml import etree

    from app.rebuild import normalise_edit_html
    for raw in ("a<br>b", "<b>bold", "&nbsp;x", "5 < 6", "<span>a</span>&amp;"):
        etree.fromstring(f"<w>{normalise_edit_html(raw)}</w>")


def test_empty_edit_normalises_to_empty():
    from app.rebuild import normalise_edit_html
    assert normalise_edit_html("   ") == ""


# ── the sidecar's save: anchoring an edit by TEXT, never by row index ─────────

def _book_with_chapter(tmp_path, monkeypatch, body: str, *, pass_kind="polish"):
    """A minimal book whose one chapter holds `body`, wired into book_paths."""
    import app.storage as storage
    import cli.sidecar as sc

    paths = _paths(tmp_path)
    paths.source.write_bytes(b"not a real epub")
    d = paths.chapters if pass_kind == PASS_TRANSLATE else paths.polish_chapters
    d.mkdir(parents=True, exist_ok=True)
    sid = storage.safe_id("ch1")
    (d / f"{sid}.xhtml").write_bytes(_xhtml(body))
    monkeypatch.setattr(sc, "book_paths", lambda _id: paths, raising=False)
    monkeypatch.setattr(storage, "book_paths", lambda _id: paths)
    return paths, sid


def test_save_anchors_an_edit_by_its_text(tmp_path, monkeypatch):
    """The viewer's rows come from COMPARE_BLOCK_SELECTOR and the backend files
    edits against _find_paragraphs — not the same list (D-404). So the viewer
    sends the TEXT and this side finds the block."""
    from cli.sidecar import _save_chapter_edits_impl

    paths, sid = _book_with_chapter(tmp_path, monkeypatch,
                                    "<p>Alpha</p><p>Beta</p><p>Gamma</p>")

    res = _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1", [
        {"was": "Beta", "html": "Beta, rewritten"},
    ])

    assert res["ok"] is True
    assert res["blocks"] == 1
    assert res["unmatched"] == []
    stored = load_chapter_edits(paths, PASS_POLISH, sid)
    assert list(stored.blocks) == [1]              # the SECOND block, found by text
    assert stored.blocks[1].html == "Beta, rewritten"


def test_save_uses_occurrence_to_disambiguate_a_repeated_paragraph(tmp_path, monkeypatch):
    from cli.sidecar import _save_chapter_edits_impl

    paths, sid = _book_with_chapter(tmp_path, monkeypatch,
                                    "<p>Same</p><p>Other</p><p>Same</p>")

    _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1", [
        {"was": "Same", "html": "the second one", "occurrence": 1},
    ])

    stored = load_chapter_edits(paths, PASS_POLISH, sid)
    assert list(stored.blocks) == [2]


def test_save_reports_text_it_cannot_find_instead_of_guessing(tmp_path, monkeypatch):
    from cli.sidecar import _save_chapter_edits_impl

    paths, sid = _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")

    res = _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1", [
        {"was": "a paragraph that is not here", "html": "x"},
    ])

    assert res["ok"] is True
    assert res["blocks"] == 0
    assert res["unmatched"] == ["a paragraph that is not here"]
    assert load_chapter_edits(paths, PASS_POLISH, sid) is None


def test_save_normalises_browser_html_on_the_way_in(tmp_path, monkeypatch):
    from cli.sidecar import _save_chapter_edits_impl

    paths, sid = _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")

    _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1", [
        {"was": "Alpha", "html": 'one<br><span class="x" onclick="evil()">two</span>'},
    ])

    stored = load_chapter_edits(paths, PASS_POLISH, sid)
    # `<br>` closed, the handler gone, the styling kept.
    assert stored.blocks[0].html == 'one<br/><span class="x">two</span>'


def test_save_dry_runs_and_reports_what_would_apply(tmp_path, monkeypatch):
    """The user learns here — still looking at the paragraph — rather than at
    rebuild time with the dialog long closed."""
    from cli.sidecar import _save_chapter_edits_impl

    _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")
    res = _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1", [
        {"was": "Alpha", "html": "fine"},
    ])
    assert res["would_apply"] == 1
    assert res["stale"] == 0
    assert res["unparsable"] == 0


def test_save_an_empty_list_reverts_the_chapter(tmp_path, monkeypatch):
    from cli.sidecar import _save_chapter_edits_impl

    paths, sid = _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")
    _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1",
                             [{"was": "Alpha", "html": "x"}])
    assert load_chapter_edits(paths, PASS_POLISH, sid) is not None

    res = _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1", [])
    assert res["ok"] is True and res["blocks"] == 0
    assert load_chapter_edits(paths, PASS_POLISH, sid) is None


def test_save_never_writes_the_machines_chapter_file(tmp_path, monkeypatch):
    from cli.sidecar import _save_chapter_edits_impl

    paths, sid = _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")
    chapter = paths.polish_chapters / f"{sid}.xhtml"
    before = chapter.read_bytes()

    _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1",
                             [{"was": "Alpha", "html": "rewritten"}])

    assert chapter.read_bytes() == before


def test_save_rejects_an_unknown_pass(tmp_path, monkeypatch):
    from cli.sidecar import _save_chapter_edits_impl

    _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")
    res = _save_chapter_edits_impl("abc123def456", "afterword", "ch1", [])
    assert res["ok"] is False
    assert "pass" in res["error"].lower()


def test_save_rejects_a_chapter_that_has_no_file_in_that_pass(tmp_path, monkeypatch):
    """Editing the polished column of a book with no polish must fail loudly,
    not write an overlay nothing will ever read."""
    from cli.sidecar import _save_chapter_edits_impl

    _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>", pass_kind=PASS_POLISH)
    res = _save_chapter_edits_impl("abc123def456", PASS_TRANSLATE, "ch1",
                                   [{"was": "Alpha", "html": "x"}])
    assert res["ok"] is False


# ── the book-wide save: what find-and-replace commits through ────────────────

def _book_with_chapters(tmp_path, monkeypatch, chapters: dict[str, str],
                        *, pass_kind="polish"):
    import app.storage as storage
    import cli.sidecar as sc

    paths = _paths(tmp_path)
    paths.source.write_bytes(b"not a real epub")
    d = paths.chapters if pass_kind == PASS_TRANSLATE else paths.polish_chapters
    d.mkdir(parents=True, exist_ok=True)
    sids = {}
    for cid, body in chapters.items():
        sid = storage.safe_id(cid)
        sids[cid] = sid
        (d / f"{sid}.xhtml").write_bytes(_xhtml(body))
    monkeypatch.setattr(sc, "book_paths", lambda _id: paths, raising=False)
    monkeypatch.setattr(storage, "book_paths", lambda _id: paths)
    return paths, sids


def test_book_save_stores_every_chapter_in_one_call(tmp_path, monkeypatch):
    from cli.sidecar import _save_book_edits_impl

    paths, sids = _book_with_chapters(tmp_path, monkeypatch, {
        "ch1": "<p>The dome fell</p><p>nothing here</p>",
        "ch2": "<p>Another dome</p>",
    })

    res = _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [{"was": "The dome fell", "html": "The kupolen fell"}]},
        {"chapter_id": "ch2", "blocks": [{"was": "Another dome", "html": "Another kupolen"}]},
    ])

    assert res["ok"] is True
    assert res["chapters"] == 2
    assert res["blocks"] == 2
    assert res["would_apply"] == 2
    assert res["chapters_failed"] == []
    assert load_chapter_edits(paths, PASS_POLISH, sids["ch1"]).blocks[0].html == "The kupolen fell"
    assert load_chapter_edits(paths, PASS_POLISH, sids["ch2"]).blocks[0].html == "Another kupolen"


def test_book_save_replaces_a_chapters_whole_overlay(tmp_path, monkeypatch):
    """Each chapter's overlay is REPLACED by what it is given — which is why the
    frontend has to re-send the edits it is keeping. A partial payload here means
    the omitted edits are gone, and that has to stay true and tested rather than
    become an accident."""
    from cli.sidecar import _save_book_edits_impl

    paths, sids = _book_with_chapters(tmp_path, monkeypatch,
                                      {"ch1": "<p>one</p><p>two</p>"})
    _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [
            {"was": "one", "html": "ONE"}, {"was": "two", "html": "TWO"}]},
    ])
    assert len(load_chapter_edits(paths, PASS_POLISH, sids["ch1"]).blocks) == 2

    _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [{"was": "one", "html": "ONE"}]},
    ])
    assert len(load_chapter_edits(paths, PASS_POLISH, sids["ch1"]).blocks) == 1


def test_book_save_leaves_chapters_absent_from_the_payload_alone(tmp_path, monkeypatch):
    from cli.sidecar import _save_book_edits_impl

    paths, sids = _book_with_chapters(tmp_path, monkeypatch,
                                      {"ch1": "<p>one</p>", "ch2": "<p>two</p>"})
    _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [{"was": "one", "html": "ONE"}]},
        {"chapter_id": "ch2", "blocks": [{"was": "two", "html": "TWO"}]},
    ])
    _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [{"was": "one", "html": "ONE!"}]},
    ])

    assert load_chapter_edits(paths, PASS_POLISH, sids["ch1"]).blocks[0].html == "ONE!"
    assert load_chapter_edits(paths, PASS_POLISH, sids["ch2"]).blocks[0].html == "TWO"


def test_book_save_reports_a_chapter_it_could_not_write(tmp_path, monkeypatch):
    """One bad chapter must not sink a book-wide replacement, and must not be
    silent either."""
    from cli.sidecar import _save_book_edits_impl

    _book_with_chapters(tmp_path, monkeypatch, {"ch1": "<p>one</p>"})
    res = _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [{"was": "one", "html": "ONE"}]},
        {"chapter_id": "ghost", "blocks": [{"was": "x", "html": "y"}]},
    ])

    assert res["ok"] is True
    assert res["blocks"] == 1
    assert res["chapters_failed"] == ["ghost"]


def test_book_save_collects_unmatched_text_across_chapters(tmp_path, monkeypatch):
    from cli.sidecar import _save_book_edits_impl

    _book_with_chapters(tmp_path, monkeypatch, {"ch1": "<p>one</p>", "ch2": "<p>two</p>"})
    res = _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [{"was": "not present", "html": "x"}]},
        {"chapter_id": "ch2", "blocks": [{"was": "also missing", "html": "y"}]},
    ])
    assert sorted(res["unmatched"]) == ["also missing", "not present"]
    assert res["blocks"] == 0


def test_book_save_rejects_an_unknown_pass(tmp_path, monkeypatch):
    from cli.sidecar import _save_book_edits_impl

    _book_with_chapters(tmp_path, monkeypatch, {"ch1": "<p>one</p>"})
    res = _save_book_edits_impl("abc123def456", "afterword", [])
    assert res["ok"] is False


def test_book_save_rejects_a_payload_that_is_not_a_list(tmp_path, monkeypatch):
    from cli.sidecar import _save_book_edits_impl

    _book_with_chapters(tmp_path, monkeypatch, {"ch1": "<p>one</p>"})
    res = _save_book_edits_impl("abc123def456", PASS_POLISH, {"ch1": []})
    assert res["ok"] is False


def test_both_save_paths_anchor_identically(tmp_path, monkeypatch):
    """A replacement that resolved blocks differently from a typed edit would be
    a second, subtly different editor. Both go through _resolve_and_save_chapter."""
    from cli.sidecar import _save_book_edits_impl, _save_chapter_edits_impl

    paths, sids = _book_with_chapters(tmp_path, monkeypatch,
                                      {"ch1": "<p>Same</p><p>x</p><p>Same</p>"})

    _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1",
                             [{"was": "Same", "html": "A", "occurrence": 1}])
    via_chapter = dict(load_chapter_edits(paths, PASS_POLISH, sids["ch1"]).blocks)

    _save_book_edits_impl("abc123def456", PASS_POLISH, [
        {"chapter_id": "ch1", "blocks": [{"was": "Same", "html": "A", "occurrence": 1}]},
    ])
    via_book = dict(load_chapter_edits(paths, PASS_POLISH, sids["ch1"]).blocks)

    assert list(via_chapter) == list(via_book) == [2]


# ── undoing the whole book ───────────────────────────────────────────────────

def test_clear_all_edits_removes_every_overlay_and_reports_what_it_removed(tmp_path):
    from app.rebuild import clear_all_edits

    paths = _paths(tmp_path)
    save_chapter_edits(paths, PASS_POLISH, "ch1", "ch1",
                       {0: BlockEdit(0, "a", "x"), 4: BlockEdit(4, "b", "y")})
    save_chapter_edits(paths, PASS_POLISH, "ch2", "ch2", {1: BlockEdit(1, "c", "z")})

    assert clear_all_edits(paths, PASS_POLISH) == (3, 2)
    assert count_edits(paths, PASS_POLISH) == (0, 0)
    assert load_chapter_edits(paths, PASS_POLISH, "ch1") is None
    assert load_chapter_edits(paths, PASS_POLISH, "ch2") is None


def test_clear_all_edits_leaves_the_other_pass_alone(tmp_path):
    """A book with both a translation and a polish has two independent sets of
    edits; undoing one must not touch the other."""
    from app.rebuild import clear_all_edits

    paths = _paths(tmp_path)
    save_chapter_edits(paths, PASS_TRANSLATE, "ch1", "ch1", {0: BlockEdit(0, "draft", "x")})
    save_chapter_edits(paths, PASS_POLISH, "ch1", "ch1", {0: BlockEdit(0, "polished", "x")})

    clear_all_edits(paths, PASS_POLISH)

    assert count_edits(paths, PASS_POLISH) == (0, 0)
    assert count_edits(paths, PASS_TRANSLATE) == (1, 1)


def test_clear_all_edits_on_a_book_with_none_is_a_no_op(tmp_path):
    from app.rebuild import clear_all_edits
    assert clear_all_edits(_paths(tmp_path), PASS_POLISH) == (0, 0)


def test_clear_all_edits_never_touches_the_machines_chapters(tmp_path, monkeypatch):
    """Undo everything is a directory removal, not a restore — the machine's own
    text was never written, so there is nothing to put back."""
    from app.rebuild import clear_all_edits
    from cli.sidecar import _save_chapter_edits_impl

    paths, sid = _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")
    chapter = paths.polish_chapters / f"{sid}.xhtml"
    before = chapter.read_bytes()
    _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1",
                             [{"was": "Alpha", "html": "rewritten"}])

    clear_all_edits(paths, PASS_POLISH)

    assert chapter.read_bytes() == before


def test_clear_command_rejects_an_unknown_pass(tmp_path, monkeypatch):
    from cli.sidecar import _clear_book_edits_impl

    _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p>")
    res = _clear_book_edits_impl("abc123def456", "afterword")
    assert res["ok"] is False


def test_clear_command_reports_the_counts(tmp_path, monkeypatch):
    from cli.sidecar import _clear_book_edits_impl, _save_chapter_edits_impl

    _book_with_chapter(tmp_path, monkeypatch, "<p>Alpha</p><p>Beta</p>")
    _save_chapter_edits_impl("abc123def456", PASS_POLISH, "ch1", [
        {"was": "Alpha", "html": "A"}, {"was": "Beta", "html": "B"}])

    res = _clear_book_edits_impl("abc123def456", PASS_POLISH)
    assert res["ok"] is True
    assert res["blocks"] == 2
    assert res["chapters"] == 1


# ── what a chapter is called on screen ───────────────────────────────────────

def _doc(body: str) -> bytes:
    return _xhtml(body)


def test_a_toc_title_wins_over_everything():
    from cli.sidecar import _chapter_label
    assert _chapter_label("Chapter One", "OEBPS/c01.xhtml", "c01",
                          _doc("<h1>Something else</h1>")) == "Chapter One"


def test_a_toc_titles_embedded_newlines_are_collapsed():
    """TOC titles often carry them — "I\\nRESURRECTION AND DEATH" — and they look
    broken in a dropdown."""
    from cli.sidecar import _chapter_label
    assert _chapter_label("I\nRESURRECTION AND DEATH", "c.xhtml", "c",
                          _doc("<p>x</p>")) == "I RESURRECTION AND DEATH"


def test_the_chapters_own_heading_is_used_when_the_toc_is_silent():
    """MEASURED: 30.5% of the chapters the compare view shows had no TOC entry
    and fell through to a file name; the heading brings that to 0.7%."""
    from cli.sidecar import _chapter_label
    assert _chapter_label(None, "OEBPS/DICK_9780307497192_EPUB_C01_R1.HTM", "c01",
                          _doc("<h1>Prologue</h1><p>text</p>")) == "Prologue"


def test_the_heading_keeps_its_own_case():
    """app.epub._first_heading_text lowercases because it CLASSIFIES documents.
    A label is not a classification key."""
    from cli.sidecar import _chapter_label
    assert _chapter_label(None, "c.xhtml", "c",
                          _doc("<h2>Dead Reckoning</h2>")) == "Dead Reckoning"


def test_a_filename_fallback_loses_its_directory_and_extension():
    """Not a title, but it stops every chapter in the rail truncating to the
    same path prefix."""
    from cli.sidecar import _chapter_label
    assert _chapter_label(None, "OEBPS/DICK_9780307497192_EPUB_C01_R1.HTM", "c01",
                          _doc("<p>no heading here</p>")) == "DICK_9780307497192_EPUB_C01_R1"


def test_an_id_that_is_not_a_filename_is_left_alone():
    from cli.sidecar import _chapter_label
    assert _chapter_label(None, "Introduction", "c01", _doc("<p>x</p>")) == "Introduction"


def test_an_unparseable_chapter_still_gets_a_label():
    from cli.sidecar import _chapter_label
    assert _chapter_label(None, "OEBPS/c01.xhtml", "c01", b"\xff\xfe not xml") == "c01"


def test_an_empty_heading_does_not_become_the_label():
    from cli.sidecar import _chapter_label
    assert _chapter_label(None, "OEBPS/c01.xhtml", "c01",
                          _doc("<h1>   </h1><p>text</p>")) == "c01"


def test_a_blank_heading_is_skipped_for_the_next_real_one():
    """Decorative empty headings are common in converted EPUBs — an <h1> holding
    only an image or a rule, with the actual title in the <h2> below it. Stopping
    at the first heading found would send those chapters to the file name."""
    from cli.sidecar import _chapter_label
    assert _chapter_label(None, "OEBPS/c01.xhtml", "c01",
                          _doc("<h1> </h1><h2>The Real Title</h2>")) == "The Real Title"
