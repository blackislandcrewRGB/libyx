"""A reader can say what a paragraph IS — quotation, verse, list item, caption.

The import finds a quotation only by its indent, and the structure pass's
precision on quotations is not good enough to act on
(docs/PDF_TYPOGRAPHY_INVESTIGATION.md §7b–7c). A person looking at the printed
page knows. `set_kind` is that person's answer, and it may change the tag and
the class and nothing else — so every address still names the same paragraph,
the undo is the same op with the old type, and the translator still sees one
block where there was one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_source_edit import make_epub, read_chapter, texts  # noqa: E402

from app.source_edit import apply_source_ops  # noqa: E402

CHAPTER = b"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>One</title></head>
<body>
<h1>Chapter One</h1>
<p>Consider his account:</p>
<p class="libyx-verse">The term in its simplest sense means something offensive.</p>
<p class="first">Prose follows the quotation.</p>
<blockquote>An extract the import already found.</blockquote>
<blockquote><p>A publisher's quotation, wrapped.</p></blockquote>
<blockquote><p>One of two.</p><p>Two of two.</p></blockquote>
</body></html>"""


def kind(op_kind: str, was: str) -> list[dict]:
    return [{"op": "set_kind", "chapter_id": "c1", "was": was, "kind": op_kind}]


def test_a_paragraph_becomes_a_quotation_and_back():
    was = "The term in its simplest sense means something offensive."
    before = make_epub(CHAPTER)
    quoted = apply_source_ops(before, kind("quote", was))
    assert quoted.applied == 1, [r.detail for r in quoted.reports]
    doc = read_chapter(quoted.epub_bytes)
    assert f"<blockquote>{was}</blockquote>" in doc, "the verse mark must go with it"
    assert quoted.reports[0].now == "verse → quote"
    assert texts(quoted.epub_bytes) == texts(before), "one block stays one block"

    back = apply_source_ops(quoted.epub_bytes, kind("verse", was))
    assert back.applied == 1
    assert f'<p class="libyx-verse">{was}</p>' in read_chapter(back.epub_bytes)


def test_only_libyx_classes_are_replaced():
    was = "Prose follows the quotation."
    out = apply_source_ops(make_epub(CHAPTER), kind("caption", was))
    assert f'<p class="first libyx-caption">{was}</p>' in read_chapter(out.epub_bytes)
    out = apply_source_ops(out.epub_bytes, kind("para", was))
    assert f'<p class="first">{was}</p>' in read_chapter(out.epub_bytes)


def test_an_import_quotation_becomes_prose():
    was = "An extract the import already found."
    out = apply_source_ops(make_epub(CHAPTER), kind("para", was))
    assert out.applied == 1
    assert f"<p>{was}</p>" in read_chapter(out.epub_bytes)


def test_a_wrapped_quotation_of_one_paragraph_is_unwrapped():
    was = "A publisher's quotation, wrapped."
    out = apply_source_ops(make_epub(CHAPTER), kind("para", was))
    assert out.applied == 1
    doc = read_chapter(out.epub_bytes)
    assert f"<p>{was}</p>" in doc and f"<blockquote><p>{was}" not in doc


def test_a_paragraph_inside_a_longer_quotation_is_refused():
    out = apply_source_ops(make_epub(CHAPTER), kind("para", "One of two."))
    assert out.applied == 0
    assert "part of a longer quotation" in out.reports[0].detail
    assert read_chapter(out.epub_bytes) == CHAPTER.decode()


def test_quoting_what_is_already_a_quotation_changes_nothing():
    was = "A publisher's quotation, wrapped."
    out = apply_source_ops(make_epub(CHAPTER), kind("quote", was))
    assert out.applied == 1
    assert f"<blockquote><p>{was}</p></blockquote>" in read_chapter(out.epub_bytes)


def test_an_unknown_type_is_refused():
    out = apply_source_ops(make_epub(CHAPTER), kind("sidebar", "Consider his account:"))
    assert out.applied == 0 and "Unknown paragraph type" in out.reports[0].detail


@pytest.mark.parametrize("target", ["quote", "para", "verse", "listitem", "caption"])
def test_the_words_never_change(target):
    before = make_epub(CHAPTER)
    out = apply_source_ops(before, kind(target, "Consider his account:"))
    assert texts(out.epub_bytes) == texts(before)


def test_the_view_offers_it_with_an_undo():
    main = (Path(__file__).resolve().parents[1] / "src/main.ts").read_text(encoding="utf-8")
    body = main[main.index("async function proofSetKind("):]
    body = body[: body.index("\n}\n")]
    assert 'op: "set_kind"' in body
    assert "inverse: [op(before)]" in body
    assert 'e.code === "KeyQ"' in main
    from app.source_edit import BLOCK_KINDS

    kinds = main[main.index("const PROOF_KINDS"):]
    kinds = kinds[: kinds.index("\n")]
    for k in BLOCK_KINDS:
        assert f'"{k}"' in kinds, f"{k} is not offered in the view"
