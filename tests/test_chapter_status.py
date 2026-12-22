"""Tests for the chapter review view's two halves.

1. `compute_chapter_states` — what actually happened to each chapter of a book
   that has already been run. The load-bearing case is that a chapter the user
   *chose to skip* and a chapter that was *selected and came back untranslated
   anyway* are byte-identical on disk, so the state must come from the RUN's own
   record — never from the file, and never from the classifier's opinion today
   (which is what mislabelled The Reckoning's skipped bibliography as "was
   selected").

2. `invalidate_chapters_for_retranslate` — the explicit "do these again" list.
   Its reason for existing is a regression guard: re-ticking an already-selected
   chapter does not change its override, so the override diff alone clears
   nothing and the run silently reuses the old file.

Background: docs/ECHO_UNTRANSLATED_OUTPUT_INVESTIGATION.md and
docs/CHAPTER_REVIEW_VIEW_DESIGN.md.
"""

from __future__ import annotations

from pathlib import Path

import cli.sidecar as sidecar
from app.chapter_status import (
    STATE_GAPS,
    STATE_MISSING,
    STATE_NO_TEXT,
    STATE_UNKNOWN,
    STATE_TRANSLATED,
    STATE_UNCHANGED_SELECTED,
    STATE_UNCHANGED_SKIPPED,
    STATE_UNCHANGED_UNKNOWN,
    compute_chapter_states,
)
from app.storage import (
    BookPaths,
    invalidate_chapters_for_retranslate,
    safe_id,
)


def _xhtml(*paragraphs: str) -> bytes:
    body = "".join(f"<p>{p}</p>" for p in paragraphs)
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        f"{body}</body></html>"
    ).encode("utf-8")


SRC = _xhtml("The quick brown fox.", "It jumped over the lazy dog.")
TRANSLATED = _xhtml("Den snabba bruna räven.", "Den hoppade över den lata hunden.")
HALF = _xhtml("Den snabba bruna räven.", "It jumped over the lazy dog.")


def _book(tmp_path: Path, files: dict[str, bytes]) -> Path:
    chapters = tmp_path / "chapters"
    chapters.mkdir(parents=True, exist_ok=True)
    for cid, raw in files.items():
        (chapters / f"{safe_id(cid)}.xhtml").write_bytes(raw)
    return chapters


# ── the five states ──────────────────────────────────────────────────────────

def test_translated_chapter(tmp_path: Path) -> None:
    chapters = _book(tmp_path, {"c1": TRANSLATED})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters, skipped_names=set())
    assert st["c1"].state == STATE_TRANSLATED
    assert st["c1"].unchanged_blocks == 0
    assert st["c1"].total_blocks == 2


def test_selected_but_came_back_identical(tmp_path: Path) -> None:
    """The defect this whole feature exists for: the chapter was selected and
    every paragraph came back exactly as the source."""
    chapters = _book(tmp_path, {"c1": SRC})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters, skipped_names=set())
    assert st["c1"].state == STATE_UNCHANGED_SELECTED
    assert (st["c1"].unchanged_blocks, st["c1"].total_blocks) == (2, 2)


def test_deliberately_skipped_is_byte_identical_but_a_different_state(
    tmp_path: Path,
) -> None:
    """Same bytes on disk as the case above — only the run record differs. If
    this ever collapses into one state the view starts accusing the user of
    their own choices."""
    chapters = _book(tmp_path, {"c1": SRC})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters,
        skipped_names={"c1.xhtml"})
    assert st["c1"].state == STATE_UNCHANGED_SKIPPED


def test_regression_the_gamble_bibliography(tmp_path: Path) -> None:
    """The bug this hierarchy was rebuilt for.

    The Reckoning's bibliography was skipped by the run, but the heuristic would
    translate it (default_skip=False) and the book carries no chapter_overrides —
    0 of 75 books do. Reconstructing intent from the classifier therefore
    reported "was selected" for a chapter the user had declined. The run's own
    record has to win.
    """
    chapters = _book(tmp_path, {"bib": SRC})
    st = compute_chapter_states(
        [("bib", "xhtml/bib_r1.xhtml", SRC)], chapters_dir=chapters,
        overrides=None, skipped_names={"xhtml/bib_r1.xhtml"})
    assert st["bib"].state == STATE_UNCHANGED_SKIPPED


def test_run_record_present_but_silent_means_selected(tmp_path: Path) -> None:
    chapters = _book(tmp_path, {"c1": SRC})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters,
        skipped_names={"other.xhtml"})
    assert st["c1"].state == STATE_UNCHANGED_SELECTED


def test_no_record_at_all_is_unknown_not_a_guess(tmp_path: Path) -> None:
    """26 of 75 books have neither record. Claiming either intent there is what
    produced the original defect, so the state says so instead."""
    chapters = _book(tmp_path, {"c1": SRC})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters, skipped_names=None)
    assert st["c1"].state == STATE_UNCHANGED_UNKNOWN


def test_override_is_believed_where_the_run_record_is_silent(
    tmp_path: Path,
) -> None:
    chapters = _book(tmp_path, {"c1": SRC})
    doc = [("c1", "c1.xhtml", SRC)]
    st = compute_chapter_states(
        doc, chapters_dir=chapters, overrides={"c1": True},
        skipped_names={"other.xhtml"})
    assert st["c1"].state == STATE_UNCHANGED_SELECTED
    st = compute_chapter_states(
        doc, chapters_dir=chapters, overrides={"c1": False}, skipped_names=None)
    assert st["c1"].state == STATE_UNCHANGED_SKIPPED


def test_run_record_beats_a_contradicting_override(tmp_path: Path) -> None:
    """They should agree. When they do not, what the run DID wins over what the
    stored selection claims it would have done."""
    chapters = _book(tmp_path, {"c1": SRC})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters,
        overrides={"c1": True}, skipped_names={"c1.xhtml"})
    assert st["c1"].state == STATE_UNCHANGED_SKIPPED


def test_markers_win_over_everything(tmp_path: Path) -> None:
    stamped = _xhtml(
        'Den snabba bruna räven.',
        '<span data-epyx-untranslated="true">It jumped.</span>'
        "<!-- EPYX-UNTRANSLATED-1 -->",
    )
    chapters = _book(tmp_path, {"c1": stamped})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters, skipped_names=set())
    assert st["c1"].state == STATE_GAPS


def test_missing_file(tmp_path: Path) -> None:
    """A chapter with no file, in a book that HAS been run — the directory must
    hold something, or the empty-dir guard correctly reports no prior run."""
    chapters = _book(tmp_path, {"other": TRANSLATED})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters, skipped_names=set())
    assert st["c1"].state == STATE_MISSING
    assert st["c1"].total_blocks is None


def test_empty_chapters_dir_is_no_prior_run_not_188_missing_chapters(
    tmp_path: Path,
) -> None:
    """chapters/ can exist without a run having written anything. Reporting every
    chapter as "not translated" for a book nobody translated is a fabricated
    defect — and on this machine it would have hit 23 books, one of them across
    all 188 of its chapters."""
    chapters = tmp_path / "chapters"
    chapters.mkdir()
    assert compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters) == {}


def test_a_chapter_with_no_text_is_not_translated(tmp_path: Path) -> None:
    """A cover or a title-page image has no letter-bearing block. Nothing was
    translated because there was nothing to translate — reporting "translated"
    claims work that never happened. 200 of 2 962 chapters on this machine."""
    cover = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        '<div><img src="cover.jpg"/></div></body></html>'
    ).encode("utf-8")
    chapters = _book(tmp_path, {"cvi": cover})
    st = compute_chapter_states(
        [("cvi", "cover.xhtml", cover)], chapters_dir=chapters,
        skipped_names={"cover.xhtml"})
    assert st["cvi"].state == STATE_NO_TEXT
    assert (st["cvi"].unchanged_blocks, st["cvi"].total_blocks) == (0, 0)


def test_partly_unchanged_stays_translated(tmp_path: Path) -> None:
    """Reported through the numbers, not a sixth state: measured precision on
    "some blocks identical" is ~5%, so it must inform, never accuse."""
    chapters = _book(tmp_path, {"c1": HALF})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters, skipped_names=set())
    assert st["c1"].state == STATE_TRANSLATED
    assert (st["c1"].unchanged_blocks, st["c1"].total_blocks) == (1, 2)


# ── degradation ──────────────────────────────────────────────────────────────

def test_no_chapters_dir_means_no_prior_state(tmp_path: Path) -> None:
    assert compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=tmp_path / "nope") == {}


def test_block_count_mismatch_reports_unknown_not_zero(tmp_path: Path) -> None:
    """A restructured chapter cannot be lined up block-for-block; claiming 0
    unchanged — or calling it translated — would be a silent lie."""
    chapters = _book(tmp_path, {"c1": _xhtml("only one")})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", SRC)], chapters_dir=chapters, skipped_names=set())
    assert st["c1"].state == STATE_UNKNOWN
    assert st["c1"].unchanged_blocks is None
    assert st["c1"].total_blocks is None


def test_letterless_blocks_are_not_counted(tmp_path: Path) -> None:
    """Matches count_untranslated_blocks: an ellipsis scene-break is identical
    in every language and must not read as an untranslated paragraph."""
    src = _xhtml("…", "The quick brown fox.")
    written = _xhtml("…", "Den snabba bruna räven.")
    chapters = _book(tmp_path, {"c1": written})
    st = compute_chapter_states(
        [("c1", "c1.xhtml", src)], chapters_dir=chapters, skipped_names=set())
    assert st["c1"].state == STATE_TRANSLATED
    assert (st["c1"].unchanged_blocks, st["c1"].total_blocks) == (0, 1)


# ── the explicit re-translate list ───────────────────────────────────────────

def test_retranslate_clears_files_and_counts_them(tmp_path: Path) -> None:
    p = BookPaths(epub_id="t", root=tmp_path)
    p.chapters.mkdir(parents=True, exist_ok=True)
    for cid in ("c1", "c2"):
        (p.chapters / f"{safe_id(cid)}.xhtml").write_bytes(SRC)
        (p.chapters / f"{safe_id(cid)}.summary").write_text("s", encoding="utf-8")

    assert invalidate_chapters_for_retranslate(p, ["c1"]) == 1
    assert not (p.chapters / f"{safe_id('c1')}.xhtml").exists()
    assert not (p.chapters / f"{safe_id('c1')}.summary").exists()
    # Untouched chapters keep their paid translation.
    assert (p.chapters / f"{safe_id('c2')}.xhtml").exists()


def test_retranslate_is_a_no_op_on_empty_input(tmp_path: Path) -> None:
    p = BookPaths(epub_id="t", root=tmp_path)
    p.chapters.mkdir(parents=True, exist_ok=True)
    (p.chapters / f"{safe_id('c1')}.xhtml").write_bytes(SRC)
    for arg in (None, [], ["", "  "]):
        assert invalidate_chapters_for_retranslate(p, arg) == 0
    assert (p.chapters / f"{safe_id('c1')}.xhtml").exists()


def test_retranslate_never_raises_on_a_missing_book(tmp_path: Path) -> None:
    p = BookPaths(epub_id="t", root=tmp_path / "gone")
    assert invalidate_chapters_for_retranslate(p, ["c1"]) == 0


def test_regression_an_unchanged_override_clears_nothing_on_its_own(
    tmp_path: Path,
) -> None:
    """The reason `retranslate_chapter_ids` exists at all.

    A chapter that was selected and came back untranslated is STILL selected
    when the user asks for it again, so its override does not change and
    `invalidate_changed_chapter_overrides` leaves the file in place — the resume
    path then skips it on file existence and the run reports success having done
    nothing. Only the explicit list breaks that.
    """
    from app.storage import (
        invalidate_changed_chapter_overrides,
        persist_book_chapter_overrides,
    )

    p = BookPaths(epub_id="t", root=tmp_path)
    p.chapters.mkdir(parents=True, exist_ok=True)
    f = p.chapters / f"{safe_id('c1')}.xhtml"
    f.write_bytes(SRC)
    persist_book_chapter_overrides(p, {"c1": True})

    # Same selection as last run → the override diff is empty.
    invalidate_changed_chapter_overrides(p, {"c1": True})
    assert f.exists(), "override diff cleared a file it should not have"

    # The explicit list is what actually forces the re-run.
    assert invalidate_chapters_for_retranslate(p, ["c1"]) == 1
    assert not f.exists()


# ── payload parsing ──────────────────────────────────────────────────────────

def test_parse_retranslate_ids() -> None:
    assert sidecar._parse_retranslate_ids({}) is None
    assert sidecar._parse_retranslate_ids({"retranslate_chapter_ids": []}) is None
    assert sidecar._parse_retranslate_ids(
        {"retranslate_chapter_ids": "c1"}) is None
    assert sidecar._parse_retranslate_ids(
        {"retranslate_chapter_ids": ["c1", 7, "", "c2"]}) == ["c1", "c2"]


def test_chapters_dir_for_assess_only_matches_a_registered_book(
    tmp_path: Path,
) -> None:
    book = tmp_path / "abc123"
    (book / "chapters").mkdir(parents=True)
    assert sidecar._chapters_dir_for_assess(
        str(book / "source.epub")) == book / "chapters"
    # A freshly-dropped local file is never charged the comparison.
    assert sidecar._chapters_dir_for_assess(str(book / "mybook.epub")) is None
    # A registered book that has not been run yet has nothing to report.
    other = tmp_path / "def456"
    other.mkdir()
    assert sidecar._chapters_dir_for_assess(str(other / "source.epub")) is None
