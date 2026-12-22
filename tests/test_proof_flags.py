"""What Proof & Fix remembers about a book between two openings.

Two facts, both of which used to evaporate when the dialog closed:

  * **the import receipt** — page numbers dropped, broken words rejoined. The
    conversion measured them, showed them once, and then they were gone. The
    book that most needs them is the one being looked at a week later, through
    the Library, where there was no receipt at all.
  * **the reader's answers** — a flagged pair judged "looks fine" has to stay
    judged, or the review queue asks the same question every time it opens and
    stops being a queue.

The address a dismissal travels under is the load-bearing part, and the test
that matters is the third one: it must survive corrections made ELSEWHERE in
the book, because that is what the reader spends the session doing.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.proof_flags import (  # noqa: E402
    apply_dismissals,
    collapse,
    flag_key,
    load_dismissed,
)
from app.storage import book_paths, load_meta, new_book  # noqa: E402

CONTAINER = b"""<?xml version="1.0"?><container version="1.0"
 xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>
 <rootfile full-path="content.opf" media-type="application/oebps-package+xml"/>
 </rootfiles></container>"""

OPF = b"""<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="i">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="i">x</dc:identifier><dc:title>T</dc:title><dc:language>en</dc:language>
</metadata>
<manifest><item id="c1" href="c1.xhtml" media-type="application/xhtml+xml"/></manifest>
<spine><itemref idref="c1"/></spine></package>"""

# The upper half is long and stops mid-sentence; the lower opens lower-case —
# the shape the frontend's rule flags. The third paragraph is the one an
# unrelated correction is made to.
TORN_UPPER = ("The commissioners had by then been sitting for eleven weeks, and the "
              "question before them was no longer whether the railway would be built "
              "but who would be made to pay for the")
TORN_LOWER = "land it would cross, which nobody in the county had yet been willing to name."

CHAPTER = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>One</title></head>
<body>
<h1>Chapter One</h1>
<p>{TORN_UPPER}</p>
<p>{TORN_LOWER}</p>
<p>An unrelated paragraph with a page number in it. 61</p>
</body></html>""".encode("utf-8")


def make_epub() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", CONTAINER)
        z.writestr("content.opf", OPF)
        z.writestr("c1.xhtml", CHAPTER)
    return buf.getvalue()


def conversion_folder(tmp_path: Path, receipt: dict | None = None,
                      dismissed: list[str] | None = None) -> Path:
    """What `convert-pdf` leaves behind: the EPUB, a hardlink, and a meta.json."""
    root = tmp_path / "conversion"
    root.mkdir()
    epub = root / "book.epub"
    epub.write_bytes(make_epub())
    (root / "source.epub").write_bytes(epub.read_bytes())
    meta: dict = {"epub_id": "", "filename": "book.epub", "title": "T"}
    if receipt is not None:
        meta["import_receipt"] = receipt
    if dismissed is not None:
        meta["proof_dismissed"] = dismissed
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


RECEIPT = {"folios_dropped": 33, "hyphens_repaired": 712, "sections_written": 9,
           "references_carried": 0, "apparatus_carried": 0, "notes": []}


# ── the address ──────────────────────────────────────────────────────────────

def test_the_key_is_the_pair_s_own_text_bounded_at_both_ends():
    key = flag_key("c1", TORN_UPPER, TORN_LOWER)
    chapter, upper, lower = key.split("\x1f")
    assert chapter == "c1"
    # The upper half is longer than the excerpt and is cut to it; the lower is
    # shorter and travels whole. Both are the halves nearest the seam.
    assert len(upper) == 120 and TORN_UPPER.endswith(upper)
    assert lower == TORN_LOWER and len(lower) < 120


def test_rewrapping_a_paragraph_is_not_a_different_paragraph():
    """The editor re-wraps whenever markup moves; the reader did not retype it."""
    assert (flag_key("c1", TORN_UPPER, TORN_LOWER)
            == flag_key("c1", TORN_UPPER.replace(" ", "\n  "), f"  {TORN_LOWER}\t"))


def test_editing_the_flagged_text_itself_is_a_different_pair():
    """Correct enough, and correctly: the pair judged is not the pair on screen."""
    assert (flag_key("c1", TORN_UPPER, TORN_LOWER)
            != flag_key("c1", TORN_UPPER + " county", TORN_LOWER))


def test_a_short_pair_still_gets_a_key():
    assert flag_key("c1", "up", "down") == "c1\x1fup\x1fdown"


# ── the store ────────────────────────────────────────────────────────────────

def test_an_answer_is_recorded_once_however_often_it_is_given():
    meta: dict = {}
    entry = {"chapter_id": "c1", "upper": TORN_UPPER, "lower": TORN_LOWER}
    apply_dismissals(meta, [entry])
    apply_dismissals(meta, [entry])
    assert load_dismissed(meta) == [flag_key("c1", TORN_UPPER, TORN_LOWER)]


def test_an_answer_can_be_taken_back_which_is_what_undo_sends():
    meta: dict = {}
    entry = {"chapter_id": "c1", "upper": TORN_UPPER, "lower": TORN_LOWER}
    apply_dismissals(meta, [entry])
    apply_dismissals(meta, restore=[entry])
    assert load_dismissed(meta) == []


def test_an_entry_with_no_text_is_ignored_rather_than_stored_as_a_blank():
    meta: dict = {}
    apply_dismissals(meta, [{"chapter_id": "c1", "upper": "  ", "lower": ""}, 17, None])
    assert load_dismissed(meta) == []


def test_a_meta_file_that_never_held_answers_reads_as_none_judged():
    assert load_dismissed({}) == []
    assert load_dismissed({"proof_dismissed": "corrupt"}) == []
    assert load_dismissed({"proof_dismissed": ["a", 3, "", "b"]}) == ["a", "b"]


def test_collapse_leaves_nothing_at_the_ends():
    assert collapse("  a \n b  ") == "a b"
    assert collapse(None) == ""  # type: ignore[arg-type]


# ── across registration: the Library route sees what the conversion measured ──

def test_the_receipt_survives_the_book_being_registered(tmp_path):
    root = conversion_folder(tmp_path, receipt=RECEIPT)
    paths = new_book("book.epub", (root / "book.epub").read_bytes(), root / "book.epub")
    assert load_meta(paths)["import_receipt"] == RECEIPT


def test_answers_given_before_registration_survive_it_too(tmp_path):
    key = flag_key("c1", TORN_UPPER, TORN_LOWER)
    root = conversion_folder(tmp_path, receipt=RECEIPT, dismissed=[key])
    paths = new_book("book.epub", (root / "book.epub").read_bytes(), root / "book.epub")
    assert load_dismissed(load_meta(paths)) == [key]


def test_an_epub_the_user_picked_themselves_carries_nothing_and_still_registers(tmp_path):
    """The ordinary case: no conversion folder, no sibling meta.json, no fuss."""
    plain = tmp_path / "hand-picked.epub"
    plain.write_bytes(make_epub())
    paths = new_book("hand-picked.epub", plain.read_bytes(), plain)
    meta = load_meta(paths)
    assert "import_receipt" not in meta
    assert load_dismissed(meta) == []


def test_registration_without_a_path_is_still_allowed(tmp_path):
    """`source_path` is optional — an older caller must not break."""
    paths = new_book("x.epub", make_epub())
    assert paths.source.exists()


def test_an_unreadable_sibling_is_not_a_failed_import(tmp_path):
    root = conversion_folder(tmp_path, receipt=RECEIPT)
    (root / "meta.json").write_text("{ not json", encoding="utf-8")
    paths = new_book("book.epub", (root / "book.epub").read_bytes(), root / "book.epub")
    assert "import_receipt" not in load_meta(paths)


# ── the command ──────────────────────────────────────────────────────────────

def dismiss(epub_id: str = "", root: str = "", **payload) -> dict:
    from cli.sidecar import _proof_flags_impl
    return _proof_flags_impl(epub_id, root, payload)


def test_an_answer_reaches_the_book_s_own_meta_file(tmp_path):
    paths = new_book("x.epub", make_epub())
    out = dismiss(epub_id=paths.epub_id,
                  dismiss=[{"chapter_id": "c1", "upper": TORN_UPPER, "lower": TORN_LOWER}])
    assert out["ok"] is True
    assert out["dismissed"] == [flag_key("c1", TORN_UPPER, TORN_LOWER)]
    assert load_dismissed(load_meta(book_paths(paths.epub_id))) == out["dismissed"]


def test_an_answer_reaches_a_conversion_folder_too(tmp_path):
    root = conversion_folder(tmp_path)
    out = dismiss(root=str(root),
                  dismiss=[{"chapter_id": "c1", "upper": TORN_UPPER, "lower": TORN_LOWER}])
    assert out["ok"] is True
    stored = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    assert load_dismissed(stored) == [flag_key("c1", TORN_UPPER, TORN_LOWER)]


def test_a_translated_book_refuses_answers_as_it_refuses_corrections(tmp_path):
    """The whole view is unreachable once a translation exists. A judgement
    recorded against a book nobody can open is a judgement nobody can take back."""
    paths = new_book("x.epub", make_epub())
    (paths.chapters).mkdir(parents=True, exist_ok=True)
    (paths.chapters / "a.xhtml").write_text("<html/>", encoding="utf-8")
    out = dismiss(epub_id=paths.epub_id,
                  dismiss=[{"chapter_id": "c1", "upper": TORN_UPPER, "lower": TORN_LOWER}])
    assert out["ok"] is False
    assert "already been translated" in out["error"]


def test_an_unknown_book_is_reported_not_created():
    out = dismiss(epub_id="deadbeefcafe",
                  dismiss=[{"chapter_id": "c1", "upper": "a", "lower": "b"}])
    assert out["ok"] is False and "Unknown book" in out["error"]


def test_a_malformed_payload_is_refused_without_writing(tmp_path):
    paths = new_book("x.epub", make_epub())
    assert dismiss(epub_id=paths.epub_id, dismiss="everything")["ok"] is False
    assert load_dismissed(load_meta(book_paths(paths.epub_id))) == []


# ── the one that matters: an answer outlives the work done around it ─────────

def test_an_answer_survives_a_correction_made_elsewhere_in_the_book(tmp_path):
    """The reader dismisses a hint, then spends the session correcting other
    paragraphs. Every one of those rewrites `source.epub`. The judgement must
    still be attached to the pair it was made about."""
    from cli.sidecar import _edit_source_impl

    paths = new_book("x.epub", make_epub())
    key = flag_key("c1", TORN_UPPER, TORN_LOWER)
    assert dismiss(epub_id=paths.epub_id,
                   dismiss=[{"chapter_id": "c1", "upper": TORN_UPPER,
                             "lower": TORN_LOWER}])["dismissed"] == [key]

    edited = _edit_source_impl(paths.epub_id, "", [{
        "op": "set_block", "chapter_id": "c1",
        "was": "An unrelated paragraph with a page number in it. 61",
        "html": "An unrelated paragraph with a page number in it."}])
    assert edited["ok"] is not False and edited["edit_applied"] == 1

    # The payload the view redraws from carries the answer forward…
    assert edited["dismissed"] == [key]
    # …and the pair is still addressed the same way after the write.
    chapter = next(c for c in edited["chapters"] if c["chapter_id"] == "c1")
    assert TORN_UPPER in chapter["source_html"]
    assert flag_key("c1", TORN_UPPER, TORN_LOWER) == key


def test_the_view_is_handed_the_receipt_and_the_answers_when_it_opens(tmp_path):
    """Both ride the payload the view already fetches — no second spawn."""
    from cli.sidecar import _compare_impl

    root = conversion_folder(tmp_path, receipt=RECEIPT)
    paths = new_book("book.epub", (root / "book.epub").read_bytes(), root / "book.epub")
    dismiss(epub_id=paths.epub_id,
            dismiss=[{"chapter_id": "c1", "upper": TORN_UPPER, "lower": TORN_LOWER}])

    payload = _compare_impl(paths.epub_id)
    assert payload["receipt"] == RECEIPT
    assert payload["dismissed"] == [flag_key("c1", TORN_UPPER, TORN_LOWER)]


def test_a_book_with_no_receipt_says_so_rather_than_inventing_zeroes(tmp_path):
    from cli.sidecar import _compare_impl

    paths = new_book("x.epub", make_epub())
    payload = _compare_impl(paths.epub_id)
    assert payload["receipt"] is None
    assert payload["dismissed"] == []


def test_the_conversion_route_reads_the_same_two_facts(tmp_path):
    from cli.sidecar import _compare_impl

    key = flag_key("c1", TORN_UPPER, TORN_LOWER)
    root = conversion_folder(tmp_path, receipt=RECEIPT, dismissed=[key])
    payload = _compare_impl("", root=root)
    assert payload["receipt"] == RECEIPT
    assert payload["dismissed"] == [key]
