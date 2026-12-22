"""Integration tests for the glossary-check wiring helpers in app/jobs.py
(_xhtml_plaintext + _run_glossary_check).

The pure matcher (tests/test_glossary_check.py) operates on plain text. These
tests cover the parts the wiring adds: extracting plain text from full chapter
XHTML documents (tags, entities, namespaces) and persisting a per-chapter
glossary_check.json when a flag fires.
"""

from __future__ import annotations

import json

from app.jobs import _run_glossary_check, _xhtml_plaintext
from app.storage import BookPaths

_XHTML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch</title></head>'
    "<body>{body}</body></html>"
)


def _doc(body: str) -> str:
    return _XHTML.format(body=body)


# ─── _xhtml_plaintext ────────────────────────────────────────────────────────

def test_xhtml_plaintext_extracts_body_and_decodes_entities():
    out = _xhtml_plaintext(_doc("<p>Joe &amp; Heldscalla</p>"))
    assert "Joe & Heldscalla" in out


def test_xhtml_plaintext_accepts_bytes_and_str():
    doc = _doc("<p>Keramiklagaren</p>")
    assert _xhtml_plaintext(doc) == _xhtml_plaintext(doc.encode("utf-8"))


def test_xhtml_plaintext_empty_input():
    assert _xhtml_plaintext("") == ""
    assert _xhtml_plaintext(b"") == ""


def test_xhtml_plaintext_text_spans_nested_tags():
    out = _xhtml_plaintext(_doc("<p>Mr <em>O'Brien</em> left</p>"))
    assert "Mr O'Brien left" in out


# ─── _run_glossary_check ─────────────────────────────────────────────────────

def test_run_glossary_check_no_glossary_returns_none(tmp_path):
    paths = BookPaths("epub1", tmp_path)
    assert _run_glossary_check(
        paths=paths, sid="ch1", chapter_id="ch1", chapter_name="ch1.xhtml",
        source_bytes=_doc("<p>Heldscalla</p>").encode(),
        translated_xhtml=_doc("<p>borgen</p>"),
        glossary=None,
    ) is None


def test_run_glossary_check_clean_translation_returns_none_no_file(tmp_path):
    paths = BookPaths("epub1", tmp_path)
    g = {"terms": [{"term": "Pot-healer", "description": "x",
                    "suggested_translation": "Keramiklagare"}]}
    out = _run_glossary_check(
        paths=paths, sid="ch1", chapter_id="ch1", chapter_name="ch1.xhtml",
        source_bytes=_doc("<p>The Pot-healer arrived.</p>").encode(),
        translated_xhtml=_doc("<p>Keramiklagaren anlände.</p>"),  # inflected, present
        glossary=g,
    )
    assert out is None
    assert not (paths.chapters / "ch1.glossary_check.json").exists()


def test_run_glossary_check_violation_persists_and_returns_summary(tmp_path):
    paths = BookPaths("epub1", tmp_path)
    g = {
        "names": ["Heldscalla"],
        "terms": [{"term": "Pot-healer", "description": "x",
                   "suggested_translation": "Keramiklagare"}],
    }
    out = _run_glossary_check(
        paths=paths, sid="ch1", chapter_id="chap_01", chapter_name="ch1.xhtml",
        source_bytes=_doc("<p>The Pot-healer reached Heldscalla.</p>").encode(),
        translated_xhtml=_doc("<p>Krukmakaren nådde borgen.</p>"),  # both dropped
        glossary=g,
    )
    assert out == {"name": 1, "term": 1, "idiom": 0, "total": 2}

    f = paths.chapters / "ch1.glossary_check.json"
    assert f.exists()
    payload = json.loads(f.read_text(encoding="utf-8"))
    assert payload["chapter_id"] == "chap_01"
    assert payload["chapter_name"] == "ch1.xhtml"
    assert payload["summary"] == out
    kinds = {v["kind"] for v in payload["violations"]}
    assert kinds == {"name", "term"}
    # The term carries its anchored target; the name is preserve-exactly.
    term_v = next(v for v in payload["violations"] if v["kind"] == "term")
    assert term_v["expected_target"] == "Keramiklagare"
    assert term_v["preserve_exactly"] is False
    name_v = next(v for v in payload["violations"] if v["kind"] == "name")
    assert name_v["preserve_exactly"] is True


def test_run_glossary_check_term_not_in_source_is_not_flagged(tmp_path):
    paths = BookPaths("epub1", tmp_path)
    g = {"terms": [{"term": "Pot-healer", "description": "x",
                    "suggested_translation": "Keramiklagare"}]}
    # Source chapter never mentions the term → nothing to enforce, no file.
    out = _run_glossary_check(
        paths=paths, sid="ch2", chapter_id="ch2", chapter_name="ch2.xhtml",
        source_bytes=_doc("<p>A quiet day passed.</p>").encode(),
        translated_xhtml=_doc("<p>En stilla dag.</p>"),
        glossary=g,
    )
    assert out is None
    assert not (paths.chapters / "ch2.glossary_check.json").exists()
