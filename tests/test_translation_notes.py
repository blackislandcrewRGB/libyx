"""Tests for app.translation_notes — the reader-facing analysis afterword.

Pure-function tests for filtering (build_analysis_notes) and rendering
(build_afterword_xhtml), plus an in-memory EpubBook injection test. No LLM
calls. See docs/LITERARY_FIDELITY_INVESTIGATION.md §10–§11.
"""

from __future__ import annotations

from lxml import etree

from app.epub_backend import Book, new_book, new_document, new_ncx, new_nav, TocLink

from app.critic import CriticIssue, CriticResult
from app.translation_notes import (
    AnalysisNotes,
    ChapterNotes,
    build_afterword_xhtml,
    build_analysis_notes,
    inject_afterword,
)


# ── helpers ──────────────────────────────────────────────────────────


def _issue(issue_type, severity, explanation="x", span=None):
    return CriticIssue(
        issue_type=issue_type,
        severity=severity,
        explanation=explanation,
        span=span,
    )


def _result(issues, model="claude-haiku-4-5-20251001"):
    return CriticResult(
        issues=list(issues),
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="polish",
        decision_reason="moderate_1",
        critic_model=model,
        timestamp="2026-01-01T00:00:00Z",
    )


# ── build_analysis_notes ─────────────────────────────────────────────


def test_filters_by_type_and_severity():
    per_chapter = [
        (
            "Chapter 1",
            _result(
                [
                    _issue("cultural_miss", "moderate", "a ref"),     # kept
                    _issue("mistranslation", "critical", "acc"),      # kept (all types now)
                    _issue("lost_subtext", "minor", "tiny"),          # dropped — too low sev
                    _issue("register_mismatch", "critical", "tone"),  # kept
                ]
            ),
        ),
    ]
    notes = build_analysis_notes(per_chapter)
    assert len(notes.chapters) == 1
    kept_types = [i.issue_type for i in notes.chapters[0].issues]
    assert kept_types == ["cultural_miss", "mistranslation", "register_mismatch"]
    assert notes.total_notes == 3
    assert notes.has_content is True


def test_drops_chapters_with_no_kept_issues():
    per_chapter = [
        ("Ch A", _result([_issue("mistranslation", "minor")])),     # dropped — too low sev
        ("Ch B", _result([_issue("cultural_miss", "moderate")])),   # kept
    ]
    notes = build_analysis_notes(per_chapter)
    assert [c.chapter_name for c in notes.chapters] == ["Ch B"]
    # Both chapters were reviewed even though one yielded no notes.
    assert notes.chapters_reviewed == 2


def test_none_results_are_skipped_not_counted():
    per_chapter = [
        ("Ch A", None),
        ("Ch B", _result([_issue("cultural_miss", "moderate")])),
    ]
    notes = build_analysis_notes(per_chapter)
    assert notes.chapters_reviewed == 1
    assert notes.total_notes == 1


def test_captures_first_critic_model():
    per_chapter = [
        ("Ch A", None),
        ("Ch B", _result([_issue("cultural_miss", "moderate")], model="claude-sonnet-4-6")),
    ]
    notes = build_analysis_notes(per_chapter)
    assert notes.critic_model == "claude-sonnet-4-6"


def test_min_severity_override_keeps_minor():
    per_chapter = [("Ch", _result([_issue("cultural_miss", "minor")]))]
    assert build_analysis_notes(per_chapter).has_content is False
    loosened = build_analysis_notes(per_chapter, min_severity="minor")
    assert loosened.total_notes == 1


def test_note_types_override_narrows():
    # All types are kept by default now; the note_types param can still narrow.
    per_chapter = [("Ch", _result([_issue("omission", "critical")]))]
    assert build_analysis_notes(per_chapter).total_notes == 1
    narrowed = build_analysis_notes(
        per_chapter, note_types=frozenset({"cultural_miss"})
    )
    assert narrowed.has_content is False


def test_empty_input():
    notes = build_analysis_notes([])
    assert notes.chapters_reviewed == 0
    assert notes.has_content is False
    assert notes.critic_model is None


# ── build_afterword_xhtml ────────────────────────────────────────────


def _notes_one():
    return AnalysisNotes(
        chapters=[
            ChapterNotes(
                chapter_name="Chapter 7",
                issues=[
                    _issue(
                        "cultural_miss",
                        "moderate",
                        "Refers to Midsummer.",
                        span="glad midsommar",
                    )
                ],
            )
        ],
        chapters_reviewed=10,
        critic_model="claude-haiku-4-5-20251001",
    )


def test_afterword_is_well_formed_xml():
    notes = _notes_one()
    xhtml = build_afterword_xhtml(notes, target_language="English")
    # Parses without error → well-formed XML.
    root = etree.fromstring(xhtml.encode("utf-8"))
    assert root.tag.endswith("html")


def test_afterword_contains_content_and_epub_type():
    notes = _notes_one()
    xhtml = build_afterword_xhtml(notes, target_language="English")
    assert "Chapter 7" in xhtml
    assert "Refers to Midsummer." in xhtml
    assert "glad midsommar" in xhtml
    assert 'epub:type="afterword"' in xhtml
    assert "Cultural reference" in xhtml  # reader-friendly category label
    assert "cultural_miss" not in xhtml   # jargon must not leak


def test_afterword_swedish_localisation():
    notes = _notes_one()
    xhtml = build_afterword_xhtml(notes, target_language="Swedish")
    assert "Om den här översättningen" in xhtml
    assert 'lang="sv"' in xhtml
    assert "Kulturell referens" in xhtml


def test_afterword_escapes_html_in_content():
    notes = AnalysisNotes(
        chapters=[
            ChapterNotes(
                chapter_name="Ch & <b>1</b>",
                issues=[_issue("lost_subtext", "moderate", "A < B & C", span='quote "x"')],
            )
        ]
    )
    xhtml = build_afterword_xhtml(notes)
    # Raw angle brackets from content must not appear unescaped.
    assert "<b>1</b>" not in xhtml
    assert "A < B & C" not in xhtml
    assert "&amp;" in xhtml
    # Still well-formed.
    etree.fromstring(xhtml.encode("utf-8"))


def test_afterword_empty_notes_renders_none_page():
    notes = AnalysisNotes(chapters=[], chapters_reviewed=5)
    xhtml = build_afterword_xhtml(notes, target_language="English")
    assert "no significant difficulties" in xhtml
    etree.fromstring(xhtml.encode("utf-8"))


# ── inject_afterword ─────────────────────────────────────────────────


def _minimal_book():
    book = new_book()
    book.set_identifier("id-test")
    book.set_title("Test Book")
    book.set_language("en")
    chap = new_document(uid="c1", file_name="c1.xhtml", title="Ch1")
    chap.set_content(b"<html><body><p>hi</p></body></html>")
    book.add_item(chap)
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.spine = ["nav", ("c1", "yes")]
    book.toc = [TocLink("c1.xhtml", "Ch1", "c1")]
    return book


def test_inject_appends_to_spine_and_toc():
    book = _minimal_book()
    xhtml = build_afterword_xhtml(_notes_one())
    ok = inject_afterword(book, xhtml, target_language="English")
    assert ok is True
    # Item added and findable.
    assert book.get_item_with_id("libyx_analysis") is not None
    # Appended at the END of the spine (back matter).
    assert book.spine[-1] == ("libyx_analysis", "yes")
    # Appended to the TOC.
    assert book.toc[-1].href == "libyx_analysis.xhtml"


def test_inject_twice_uses_unique_ids():
    book = _minimal_book()
    xhtml = build_afterword_xhtml(_notes_one())
    assert inject_afterword(book, xhtml) is True
    assert inject_afterword(book, xhtml) is True
    assert book.get_item_with_id("libyx_analysis") is not None
    assert book.get_item_with_id("libyx_analysis_v2") is not None
