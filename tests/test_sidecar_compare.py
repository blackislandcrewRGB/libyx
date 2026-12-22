"""Tests for the compare-viewer backend (`compare` one-shot sidecar subcommand).

Covers `_compare_impl` — the function that assembles a book's three per-chapter
texts (source EPUB, chapters/{sid}.xhtml, polish_chapters/{sid}.xhtml) in spine
order for the side-by-side compare viewer — plus the `compare` CLI one-shot
contract the Rust `get_polish_comparison` command invokes.

Style mirrors tests/test_sidecar_glossary_editor.py: real book on disk via
new_book, WORK_DIR redirected by the autouse _isolated_work_dir conftest fixture.
The chapter ids the fixture EPUB actually produces are discovered at runtime via
_read_spine_documents so the on-disk filenames (safe_id) match what the pipeline
would have written.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from app.epub import _read_spine_documents
from app.storage import book_paths, new_book, safe_id, write_text_atomic
from cli import sidecar

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402


def _register_two_chapter_book() -> str:
    epub_bytes = build_epub_with_landmarks(
        [
            ("bodymatter", "html/ch1.xhtml", "Chapter 1"),
            ("bodymatter", "html/ch2.xhtml", "Chapter 2"),
        ]
    )
    return new_book("book.epub", epub_bytes).epub_id


def _spine_ids(epub_id: str) -> list[str]:
    """Chapter ids in spine order — the same order the compare command reports."""
    paths = book_paths(epub_id)
    doc_items, _lm, _toc, _fx = _read_spine_documents(paths.source)
    return [chapter_id for chapter_id, _name, _content in doc_items]


def _xhtml(body: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>c</title></head>'
        f"<body><p>{body}</p></body></html>"
    )


def _write_translated(paths, chapter_id: str, text: str) -> None:
    write_text_atomic(paths.chapters / f"{safe_id(chapter_id)}.xhtml", _xhtml(text))


def _write_polished(paths, chapter_id: str, text: str, change_count: int | None = None) -> None:
    sid = safe_id(chapter_id)
    write_text_atomic(paths.polish_chapters / f"{sid}.xhtml", _xhtml(text))
    if change_count is not None:
        write_text_atomic(
            paths.polish_chapters / f"{sid}.polish_diff.json",
            json.dumps({"change_count": change_count, "changes": []}),
        )


# ── _compare_impl ───────────────────────────────────────────────────────────


def test_compare_pairs_in_spine_order_with_content_and_counts():
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    ids = _spine_ids(epub_id)
    for i, cid in enumerate(ids):
        _write_translated(paths, cid, f"translated {i}")
        # Give the first chapter a recorded change count; leave others without
        # a polish_diff.json (mirrors an unchanged chapter / older book).
        _write_polished(paths, cid, f"polished {i}", change_count=(7 if i == 0 else None))

    result = sidecar._compare_impl(epub_id)

    assert result["ok"] is True
    assert result["polished"] is True
    assert result["title"]  # from meta.json
    chapters = result["chapters"]
    # Every spine document had both sides written → all are comparable.
    assert [c["chapter_id"] for c in chapters] == ids  # spine order preserved
    assert "translated 0" in chapters[0]["translated_html"]
    assert "polished 0" in chapters[0]["polished_html"]
    assert chapters[0]["changed_blocks"] == 7
    assert chapters[1]["changed_blocks"] is None  # no polish_diff.json → None


def test_compare_reports_chapters_missing_a_side_instead_of_dropping_them():
    """A chapter with no polished file (or no translated file) is REPORTED with
    that side null — not silently omitted. A view that leaves chapters out
    without saying so is the defect D-232 was about; the frontend decides what
    to render, this function only reports what exists."""
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    ids = _spine_ids(epub_id)
    assert len(ids) >= 2
    # First chapter: translated only, never polished.
    _write_translated(paths, ids[0], "only translated")
    # Second chapter: both sides.
    _write_translated(paths, ids[1], "t")
    _write_polished(paths, ids[1], "p")

    result = sidecar._compare_impl(epub_id)
    assert result["ok"] is True
    by_id = {c["chapter_id"]: c for c in result["chapters"]}
    assert ids[0] in by_id and ids[1] in by_id
    assert "only translated" in by_id[ids[0]]["translated_html"]
    assert by_id[ids[0]]["polished_html"] is None
    assert by_id[ids[1]]["polished_html"] is not None


def test_compare_carries_the_source_text_for_every_chapter():
    """The source XHTML is the left column of both cross-language pairings, and
    it comes from the same spine parse the labels do."""
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    ids = _spine_ids(epub_id)
    for cid in ids:
        _write_translated(paths, cid, "översatt")

    result = sidecar._compare_impl(epub_id)
    assert result["translated"] is True
    assert result["polished"] is False
    by_id = {c["chapter_id"]: c for c in result["chapters"]}
    # Every document the spine yields is reported, including the nav document
    # the fixture carries — the frontend filters, this function reports.
    assert set(by_id) == set(ids)
    for cid in ids:
        c = by_id[cid]
        assert c["source_html"], "every chapter must carry its source text"
        assert isinstance(c["source_blocks"], int)
    # The fixture writes "stub for <href>" as each prose chapter's paragraph.
    prose = [c for c in result["chapters"] if "stub for" in c["source_html"]]
    assert len(prose) == 2
    assert all(c["source_blocks"] == 1 for c in prose)


def test_compare_reports_run_outcome_per_chapter():
    """Each chapter carries app.chapter_status's verdict, so the viewer can say
    which chapters were translated and which came back as the source — and, for
    the latter, whether the run skipped them on purpose."""
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    ids = _spine_ids(epub_id)
    doc_items, _lm, _toc, _fx = _read_spine_documents(paths.source)
    source_by_id = {cid: content for cid, _n, content in doc_items}
    names_by_id = {cid: name for cid, name, _c in doc_items}

    # Chapter 0: genuinely translated. Chapter 1: written back verbatim, and the
    # run's own record says it skipped it.
    _write_translated(paths, ids[0], "en riktig översättning")
    write_text_atomic(
        paths.chapters / f"{safe_id(ids[1])}.xhtml",
        source_by_id[ids[1]].decode("utf-8"),
    )
    write_text_atomic(
        paths.production_summary,
        json.dumps({"skipped_chapters": [names_by_id[ids[1]]]}),
    )

    result = sidecar._compare_impl(epub_id)
    by_id = {c["chapter_id"]: c for c in result["chapters"]}
    assert by_id[ids[0]]["state"] == "translated"
    assert by_id[ids[1]]["state"] == "unchanged_skipped"


def test_compare_reports_run_facts_with_absent_fields_left_out():
    """The header line's provenance data — model, mode, runtime, cost — comes
    from the run summaries. A field the summary doesn't carry must stay ABSENT,
    never default to 0: a book whose record predates `cost_usd` was not free
    (D-230). Raw codes only; the *_label fields are colophon labels in the
    reader's language and the UI maps the codes itself."""
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    for cid in _spine_ids(epub_id):
        _write_translated(paths, cid, "t")
    write_text_atomic(paths.production_summary, json.dumps({
        "model": "mistral/mistral-large-latest",
        "model_label": "Mistral Large",
        "mode": "batch",
        "mode_label": "Batch (asynkron)",   # colophon label — must NOT be sent
        "started_at": 100.0, "finished_at": 520.0,
        "total_chapters": 52, "translatable_chapters": 35,
        # no cost_usd
    }))

    result = sidecar._compare_impl(epub_id)
    run = result["run"]
    assert run["model"] == "mistral/mistral-large-latest"
    assert run["mode"] == "batch"
    assert "cost_usd" not in run, "an absent cost must not become 0"
    assert "mode_label" not in run and "model_label" not in run
    assert run["finished_at"] - run["started_at"] == 420.0
    # Never polished → no polish record at all, which is not an empty one.
    assert result["polish_run"] is None


def test_compare_unknown_epub_id_returns_error():
    result = sidecar._compare_impl("does-not-exist")
    assert result["ok"] is False
    assert "Unknown book" in result["error"]


def test_compare_never_run_still_reports_the_book():
    """A registered book that was never translated has an EMPTY chapters/ (the
    directory itself is created at registration, so its existence proves
    nothing). `translated` says so — but the chapters come anyway.

    This used to return an empty list, on the ground that a book with nothing to
    compare against should not pay for a spine parse. True of the COMPARISON and
    false of the book: a PDF import produces a source EPUB that nothing else in
    the app can show, so until a translation had been paid for there was no way
    to see what had been imported at all.
    """
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    assert paths.chapters.is_dir() and not list(paths.chapters.glob("*.xhtml"))

    result = sidecar._compare_impl(epub_id)
    assert result["ok"] is True
    assert result["translated"] is False
    assert result["polished"] is False
    # Every chapter, and the nav document is not one — see
    # `epub.spine_documents_from_book`. Nothing else is filtered: the function
    # reports and the frontend decides what to draw. `source_blocks` travels
    # with each chapter for that decision, and is knowable here precisely
    # because it is counted from the SOURCE rather than from an output that
    # does not exist.
    assert [c["chapter_id"] for c in result["chapters"]] == ["chap1", "chap2"]
    for chapter in result["chapters"]:
        assert chapter["source_html"], "the source is the whole point"
        assert chapter["translated_html"] is None
        assert chapter["polished_html"] is None
        assert chapter["name"], "a chapter the reader can name"
        assert chapter["source_blocks"] is not None


def test_compare_collapses_whitespace_in_chapter_name():
    """Chapter labels must not carry embedded newlines/tabs (TOC titles often
    do) — they render broken in the picker dropdown."""
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    for cid in _spine_ids(epub_id):
        _write_translated(paths, cid, "t")
        _write_polished(paths, cid, "p")

    result = sidecar._compare_impl(epub_id)
    for c in result["chapters"]:
        assert c["name"] == " ".join(c["name"].split())


# ── compare one-shot CLI contract (the exact Rust invocation) ───────────────


def test_compare_oneshot_cli_contract():
    """`python -m cli.sidecar compare <epub_id>` prints ONLY a JSON object on
    stdout (fd-1→stderr discipline keeps import/parse noise out of the channel).
    The subprocess inherits LIBYX_WORK_DIR from the autouse conftest fixture."""
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    for i, cid in enumerate(_spine_ids(epub_id)):
        _write_translated(paths, cid, f"t{i}")
        _write_polished(paths, cid, f"p{i}")

    proc = subprocess.run(
        [sys.executable, "-m", "cli.sidecar", "compare", epub_id],
        capture_output=True,
        text=True, encoding="utf-8",
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip())  # stdout is pure JSON
    assert payload["ok"] is True
    assert payload["polished"] is True
    assert len(payload["chapters"]) >= 2


def test_compare_reads_a_folder_that_is_not_a_registered_book(tmp_path):
    """A just-converted PDF has no epub_id, because a book only gets one when a
    RUN starts (`new_book` is called from the four `_handle_start*`).

    That is the whole window in which an imported book can still be checked
    before it is paid for, so `_compare_impl` takes the conversion's own folder
    instead: `source.epub` beside a meta.json, and no output directories at all.
    """
    epub_id = _register_two_chapter_book()
    registered = book_paths(epub_id)

    root = tmp_path / "libyx-pdf-xyz"
    root.mkdir()
    (root / "source.epub").write_bytes(registered.source.read_bytes())
    (root / "meta.json").write_text(
        json.dumps({"epub_id": "", "title": "A converted magazine"}),
        encoding="utf-8")

    result = sidecar._compare_impl("", root=root)
    assert result["ok"] is True
    assert result["translated"] is False
    assert result["polished"] is False
    assert result["title"] == "A converted magazine"
    assert [c["chapter_id"] for c in result["chapters"]] == ["chap1", "chap2"]
    for chapter in result["chapters"]:
        assert chapter["source_html"]
        assert chapter["translated_html"] is None
    # …and it read the folder it was given, not the registered book of the same
    # contents: no run record travels with a conversion.
    assert result["run"] is None
    assert result["edits"] == {"translate": {}, "polish": {}}


def test_the_reading_view_is_drawn_from_the_books_own_bytes(tmp_path):
    """The view and the editor have to be reading the same thing.

    `item.get_content()` hands back a pretty-printed round-trip of the parsed
    tree, and pretty-printing indents INSIDE inline markup: a paragraph written
    `<i>… newsletter. </i><i><a>Sign up here</a></i><i>.</i>` on one line comes
    back with a newline and eight spaces between each of those. The browser
    renders that as a space — the reader sees a gap before the full stop that the
    article does not have — and `source_edit`, which addresses a block by its
    text and reads the ARCHIVE, could then never match the address the view sent.
    Every correction on such a paragraph came back as "that paragraph is no
    longer in the chapter" about a paragraph in plain view.
    """
    from app.source_edit import _blocks_of, _text_of
    from app.translator import _parse_xhtml

    inline = ('<p><small><i>This article was featured in the newsletter. </i>'
              '<i><a href="https://example.com/x">Sign up for it here</a></i>'
              '<i>.</i></small></p>')
    epub_bytes = build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    with zipfile.ZipFile(io.BytesIO(epub_bytes)) as zin:
        entry = next(n for n in zin.namelist() if n.endswith("ch1.xhtml"))
        doctored = zin.read(entry).replace(b"</body>", inline.encode() + b"</body>")
        keep = {n: zin.read(n) for n in zin.namelist()}
    keep[entry] = doctored
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zout:
        for n, data in keep.items():
            zout.writestr(n, data)

    root = tmp_path / "libyx-pdf-inline"
    root.mkdir()
    (root / "source.epub").write_bytes(out.getvalue())
    (root / "meta.json").write_text(json.dumps({"epub_id": "", "title": "T"}),
                                    encoding="utf-8")

    result = sidecar._compare_impl("", root=root)
    drawn = result["chapters"][0]["source_html"]
    assert inline in drawn, "the view was handed a re-serialised copy, not the book"

    # The address the view would send, against the text the editor will look for.
    view = [_text_of(b) for b in _blocks_of(_parse_xhtml(drawn.encode("utf-8")))]
    on_disk = [_text_of(b) for b in _blocks_of(_parse_xhtml(doctored))]
    assert view == on_disk
    assert "Sign up for it here." in view[-1], "whitespace was injected before the full stop"


def test_a_translated_book_keeps_the_reading_the_pipeline_used(tmp_path):
    """The source column has to be read the same way as whatever it is lined up
    against. For Compare that is `chapters/{sid}.xhtml`, produced from the
    pipeline's own reading of the book, and the two columns pair by INDEX — so a
    source read a different way can unpair them. Measured over the 1003-EPUB
    library: 989 books read to the same block count either way and 11 do not. A
    translated book cannot be source-edited (`refuse_reason`), so there is
    nothing to gain there and a pairing to lose."""
    epub_id = _register_two_chapter_book()
    paths = book_paths(epub_id)
    _write_translated(paths, _spine_ids(epub_id)[0], "Kapitel 1")

    result = sidecar._compare_impl(epub_id)
    assert result["translated"] is True
    # **The invariant is "the same reading", not "a different string".** It was
    # asserted as `!= the raw zip entry`, which held only because the default
    # backend rebuilds a document on read and so could never hand back the
    # publisher's bytes. A backend that copies them through satisfies the real
    # requirement perfectly and failed the proxy, so the proxy is replaced by
    # the thing it stood for: the source column is the pipeline's own reading
    # of the chapter, which is what the translated column is lined up against.
    doc_items, _lm, _toc, _fx = _read_spine_documents(paths.source)
    _cid, _name, pipeline_reading = doc_items[0]
    if isinstance(pipeline_reading, bytes):
        pipeline_reading = pipeline_reading.decode("utf-8")
    assert result["chapters"][0]["source_html"] == pipeline_reading


def test_chapter_href_is_the_zip_entry_not_the_manifest_href():
    """`href` must name the archive entry, prefix and all.

    ebooklib's `item.get_name()` is the MANIFEST href — relative to the OPF —
    so for a book whose OPF lives in a subfolder it is not a zip entry at all.
    443 of the library's 1003 books (44%) are such books, and the reading view
    resolves a picture's `src` against this field: `images/a.jpg` beside
    `OEBPS/ch1.xhtml` is `OEBPS/images/a.jpg`, while the same picture beside a
    bare `ch1.xhtml` is looked up as `images/a.jpg` and silently misses.

    The assertion is against the archive itself rather than a literal, so it
    keeps its meaning whatever folder the fixture writer picks.
    """
    epub_id = _register_two_chapter_book()
    source = book_paths(epub_id).source
    with zipfile.ZipFile(source) as zf:
        entries = set(zf.namelist())
    # The fixture must actually exercise the case, or the test proves nothing.
    doc_items, _lm, _toc, _fx = _read_spine_documents(source)
    assert any(name not in entries for _cid, name, _c in doc_items), (
        "fixture EPUB keeps its OPF at the archive root — it cannot show this bug"
    )

    result = sidecar._compare_impl(epub_id)

    for chapter in result["chapters"]:
        assert chapter["href"] in entries, (
            f"href {chapter['href']!r} is not an entry in the EPUB"
        )
