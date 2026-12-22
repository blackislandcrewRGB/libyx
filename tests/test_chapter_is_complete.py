"""Tests for the _chapter_is_complete helper and the finalize-skip
behaviour it enables.

Origin: Fix C step 1 (docs/FIX_C_INVESTIGATION.md). Without
chapter-level skip, an arq retry of finalize_batch_job re-runs every
rescue LLM call from scratch — see investigation §3.2 for the empirical
14-minute retry case.

The helper is structural-only: it asserts file presence + parsability +
<body> + at least one **translatable block**, as translator._find_paragraphs
defines that set. EPYX-UNTRANSLATED markers don't disqualify a file from
being "complete" — see investigation §6 question 2 for why re-attempting
rescue on the same blocks would just spend the same tokens to no effect.

The block set used to be <p>-only, which read a fully-translated div-body
chapter as INCOMPLETE and re-billed its rescue cascade on every retry
(bug-hunt finding E2). The tests below pin both halves of the fix: the
widened set, and the <head><title> that must still not count.

Run with: python3 -m pytest tests/test_chapter_is_complete.py -v
"""

from __future__ import annotations

from pathlib import Path

from app.storage import _chapter_is_complete


_VALID_XHTML = """\
<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Ch1</title></head>
  <body><p>Hej världen.</p></body>
</html>
"""

_VALID_NO_NAMESPACE = """\
<?xml version="1.0" encoding="utf-8"?>
<html>
  <head><title>Ch1</title></head>
  <body><p>Plain.</p></body>
</html>
"""

_VALID_WITH_EPYX_MARKERS = """\
<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Ch1</title></head>
  <body>
    <p>Translated paragraph.</p>
    <p data-epyx-untranslated="42">Original block kept after rescue exhaustion.<!-- EPYX-UNTRANSLATED-42 --></p>
    <p>Another translated paragraph.</p>
  </body>
</html>
"""


# ── helper unit tests ───────────────────────────────────────────────────


def test_returns_true_for_minimal_xhtml(tmp_path: Path) -> None:
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(_VALID_XHTML, encoding="utf-8")
    assert _chapter_is_complete(chapter) is True


def test_returns_true_for_xhtml_without_default_namespace(
    tmp_path: Path,
) -> None:
    """Some EPUBs ship chapters without the default xmlns. The helper's
    namespace-fallback path must accept these."""
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(_VALID_NO_NAMESPACE, encoding="utf-8")
    assert _chapter_is_complete(chapter) is True


def test_returns_true_when_epyx_untranslated_markers_present(
    tmp_path: Path,
) -> None:
    """Per Fix C investigation §6 question 2: a chapter with
    EPYX-UNTRANSLATED markers has already been through the rescue
    cascade once. Re-attempting on retry would either succeed (same
    cost as before) or fail again (same cost, no progress). Either
    way: stop the loop, treat the file as complete."""
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(_VALID_WITH_EPYX_MARKERS, encoding="utf-8")
    assert _chapter_is_complete(chapter) is True


def test_returns_false_when_file_does_not_exist(tmp_path: Path) -> None:
    assert _chapter_is_complete(tmp_path / "absent.xhtml") is False


def test_returns_false_for_unparseable_xml(tmp_path: Path) -> None:
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(
        "<html><body><p>unclosed paragraph", encoding="utf-8",
    )
    assert _chapter_is_complete(chapter) is False


def test_returns_false_for_truncated_file(tmp_path: Path) -> None:
    """Mirrors the worst-case crash scenario from Fix C investigation
    §2.3: write_text crashed mid-flight, leaving a partial file. The
    new write helpers fix this going forward; this test guards
    against legacy files written before the fix."""
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(
        '<?xml version="1.0"?>\n<html xmlns="http://www.w3.org/1999/xhtml">\n  <body><p>hej',
        encoding="utf-8",
    )
    assert _chapter_is_complete(chapter) is False


def test_returns_false_when_body_is_missing(tmp_path: Path) -> None:
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(
        '<?xml version="1.0"?>\n<html xmlns="http://www.w3.org/1999/xhtml">'
        '\n  <head><title>X</title></head>\n</html>\n',
        encoding="utf-8",
    )
    assert _chapter_is_complete(chapter) is False


def test_returns_false_for_empty_body(tmp_path: Path) -> None:
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(
        '<?xml version="1.0"?>\n<html xmlns="http://www.w3.org/1999/xhtml">'
        '\n  <body></body>\n</html>\n',
        encoding="utf-8",
    )
    assert _chapter_is_complete(chapter) is False


# ── E2: the block set is _find_paragraphs', not <p> ─────────────────────


_DIV_BODY_CHAPTER = """\
<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Ch1</title></head>
  <body>
    <div class="para">Hon vred om nyckeln och dörren gick upp.</div>
    <div class="para">Rummet var tomt.</div>
  </body>
</html>
"""


def test_div_body_chapter_is_complete(tmp_path: Path) -> None:
    """The whole point of E2. Some publisher EPUBs (Penguin .oeb — The
    Stranger Next Door and its kind) put ALL body prose in <div class=…>
    with zero <p>; the translator reaches 101 blocks in such a chapter.
    Reading it as incomplete defeated finalize_batch_job's retry-skip and
    re-billed the rescue cascade on every retry."""
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(_DIV_BODY_CHAPTER, encoding="utf-8")
    assert _chapter_is_complete(chapter) is True


def test_heading_only_chapter_is_complete(tmp_path: Path) -> None:
    """A part-title page is a legitimately finished chapter: the <h1> is
    a translatable block and was translated."""
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(
        '<?xml version="1.0"?>\n<html xmlns="http://www.w3.org/1999/xhtml">'
        '\n  <body><h1>Första delen</h1></body>\n</html>\n',
        encoding="utf-8",
    )
    assert _chapter_is_complete(chapter) is True


def test_table_body_chapter_is_complete(tmp_path: Path) -> None:
    """<td> prose without a wrapping <p> — 42 books in the 357-EPUB scan
    (D-095) carry real prose this way."""
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(
        '<?xml version="1.0"?>\n<html xmlns="http://www.w3.org/1999/xhtml">'
        '\n  <body><table><tr><td>Hur ofta känner du dig trött?</td></tr>'
        '</table></body>\n</html>\n',
        encoding="utf-8",
    )
    assert _chapter_is_complete(chapter) is True


def test_head_title_alone_does_not_make_a_chapter_complete(
    tmp_path: Path,
) -> None:
    """_find_paragraphs matches <title> inside <head> on purpose — the
    chapter title gets translated too. But a head title is not body
    content: a chapter with nothing else must still read INCOMPLETE, or
    the widened selector would hand back a false 'complete' for every
    empty file and skip work that genuinely needs doing."""
    chapter = tmp_path / "ch01.xhtml"
    chapter.write_text(
        '<?xml version="1.0"?>\n<html xmlns="http://www.w3.org/1999/xhtml">'
        '\n  <head><title>Kapitel 1</title></head>\n  <body></body>\n</html>\n',
        encoding="utf-8",
    )
    assert _chapter_is_complete(chapter) is False


def test_block_set_stays_in_sync_with_the_translator() -> None:
    """The stale copy is what caused E2: the docstring claimed the check
    mirrored _find_paragraphs while the code had drifted to <p>-only.
    Pin the relationship itself, not a snapshot of the tag list."""
    import inspect

    from app import storage

    src = inspect.getsource(storage._chapter_is_complete)
    assert "_find_paragraphs" in src, (
        "_chapter_is_complete must call translator._find_paragraphs, not "
        "re-implement the block selector — that is how it went stale (E2)."
    )
